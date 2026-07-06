from __future__ import annotations
import math
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class PsycheConfig:
    dim: int = 10
    dt: float = 0.1
    omega: float = 0.5
    gamma: float = 1.0
    eta: float = 0.05
    tau_memory: float = 10.0
    rho: float = 0.1
    lambda_res: float = 0.5
    sigma: float = 0.8
    noise_scale: float = 0.02
    daeg_integration: bool = True

class PsycheHypernetwork:

    def __init__(self, config: PsycheConfig):
        self.cfg = config
        self.dim = config.dim
        self.state = np.random.randn(self.dim) * 0.1
        self.state = np.clip(self.state, -1, 1)
        self.ref_state = self.state.copy()
        self.memory = deque(maxlen=100)
        self.memory.append(self.state.copy())
        self.history = []
        self.consciousness_history = []
        self.emotion_history = []
        self.step_count = 0
        self.last_g_daeg: float = 1.0
        self.last_kernel: float = 1.0
        self.last_hamiltonian: float = 0.0

    def _hamiltonian(self) -> float:
        s = self.state
        H0 = 0.5 * np.sum(np.gradient(s) ** 2) + 0.5 * self.cfg.omega ** 2 * np.sum(s ** 2)
        V = self.cfg.gamma * np.sum(s ** 3)
        return float(H0 + V)

    def _emotion(self) -> Dict[str, float]:
        s = self.state
        A = float(np.tanh(np.dot(s, np.ones_like(s)) / self.dim))
        V = float(np.linalg.norm(s) / np.sqrt(self.dim))
        D = float(np.tanh(np.linalg.norm(s - self.ref_state)))
        return {'valence': A, 'arousal': V, 'drive': D}

    def _consciousness(self) -> float:
        return float(np.linalg.norm(self.state) ** 2 - 1.0)

    def _resonance(self, g_daeg: float=1.0) -> np.ndarray:
        diff = self.ref_state - self.state
        dist_sq = float(np.linalg.norm(self.state - self.ref_state) ** 2)
        kernel = math.exp(-dist_sq / (2.0 * self.cfg.sigma ** 2))
        self.last_kernel = kernel
        return self.cfg.rho * self.cfg.lambda_res * g_daeg * kernel * diff

    def step(self, stimulus: Optional[np.ndarray]=None, g_daeg: float=1.0) -> Dict:
        self.step_count += 1
        self.last_g_daeg = g_daeg
        if stimulus is not None:
            proj = np.dot(stimulus, self.state)
            feeling = proj * math.cos(float(np.linalg.norm(self.state)))
            self.state += self.cfg.dt * 0.5 * feeling * stimulus / (self.dim + 1e-08)
        H = self._hamiltonian()
        self.last_hamiltonian = H
        gradient = np.gradient(self.state)
        noise = np.random.randn(self.dim) * self.cfg.noise_scale
        self.state += self.cfg.dt * (gradient + noise)
        _g = g_daeg if self.cfg.daeg_integration else 1.0
        self.state += self.cfg.dt * self._resonance(_g)
        self.state = np.clip(self.state, -2, 2)
        emotion = self._emotion()
        self.emotion_history.append(emotion)
        consciousness = self._consciousness()
        self.consciousness_history.append(consciousness)
        self.memory.append(self.state.copy())
        self.ref_state = (1 - self.cfg.eta) * self.ref_state + self.cfg.eta * self.state
        if len(self.memory) > 10:
            mem_array = np.array(self.memory)[-10:]
            memory_avg = np.mean(mem_array, axis=0)
            thought = self.state * memory_avg
        else:
            thought = self.state.copy()
        record = {'state': self.state.copy(), 'thought': thought, 'consciousness': consciousness, 'emotion': emotion, 'hamiltonian': H, 'g_daeg': g_daeg, 'kernel': self.last_kernel}
        self.history.append(record)
        return record

    def daeg_confidence(self) -> float:
        C = self._consciousness()
        return float(max(0.01, min(1.0, 0.5 + 0.5 * math.tanh(C))))

    def daeg_state_signal(self) -> str:
        e = self._emotion()
        A, V, D = (e['valence'], e['arousal'], e['drive'])
        if A > 0.3 and V > 0.4 and (D > 0.3):
            return 'PRIDE'
        if A < -0.2 and V > 0.5 and (D > 0.3):
            return 'OVER'
        if A < -0.2 and V < 0.3 and (D < 0.1):
            return 'FOOL'
        if A < -0.1 and V > 0.4 and (D < 0.0):
            return 'UNCERT'
        if abs(A) < 0.2 and abs(D) < 0.2:
            return 'BALANCE'
        return 'LEARN'

    def summary(self) -> str:
        e = self.emotion_history[-1] if self.emotion_history else {}
        C = self.consciousness_history[-1] if self.consciousness_history else 0.0
        state_name = self.daeg_state_signal()
        return f"\n=== DAEG PSYCHE — шаг {self.step_count} ===\nСостояние: {state_name}\nСознание C: {C:+.4f}  ({('выделено' if C > 0 else 'растворено' if abs(C) < 0.1 else 'подавлено')})\nЭмоция: A={e.get('valence', 0):+.2f}  V={e.get('arousal', 0):.2f}  D={e.get('drive', 0):+.2f}\nГамильтониан: {self.last_hamiltonian:.4f}\nЯдро резонанса: {self.last_kernel:.4f}\ng_daeg: {self.last_g_daeg:.4f}\nГлубина памяти: {len(self.memory)}\n"

    def save(self, path: str) -> None:
        import json
        data = {'state': self.state.tolist(), 'ref_state': self.ref_state.tolist(), 'memory': [m.tolist() for m in list(self.memory)[-20:]], 'consciousness_history': self.consciousness_history[-100:], 'emotion_history': self.emotion_history[-100:], 'step_count': self.step_count, 'dim': self.dim}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str, config: Optional['PsycheConfig']=None) -> 'PsycheHypernetwork':
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if config is None:
            config = PsycheConfig(dim=data['dim'])
        psyche = cls(config)
        psyche.state = np.array(data['state'])
        psyche.ref_state = np.array(data['ref_state'])
        psyche.memory = deque([np.array(m) for m in data['memory']], maxlen=100)
        psyche.consciousness_history = data['consciousness_history']
        psyche.emotion_history = data['emotion_history']
        psyche.step_count = data['step_count']
        return psyche

    def plot_history(self) -> Dict:
        n = len(self.history)
        return {'steps': list(range(1, n + 1)), 'consciousness': [h['consciousness'] for h in self.history], 'valence': [h['emotion']['valence'] for h in self.history], 'arousal': [h['emotion']['arousal'] for h in self.history], 'drive': [h['emotion']['drive'] for h in self.history], 'hamiltonian': [h['hamiltonian'] for h in self.history], 'g_daeg': [h['g_daeg'] for h in self.history], 'kernel': [h.get('kernel', 1.0) for h in self.history]}

class PsycheCallback:

    def __init__(self, psyche: PsycheHypernetwork, optimizer):
        self.psyche = psyche
        self.optimizer = optimizer
        self.log: list = []

    def on_step_end(self, x_current, loss_value: float) -> Dict:
        g_daeg = float(getattr(self.optimizer, 'g_daeg', 1.0))
        try:
            import torch
            is_tensor = isinstance(x_current, torch.Tensor)
        except ImportError:
            is_tensor = False
        if is_tensor:
            x_np = x_current.detach().cpu().float().mean(0).numpy()
        else:
            x_arr = np.array(x_current, dtype=float)
            x_np = x_arr.mean(0) if x_arr.ndim > 1 else x_arr
        dim = self.psyche.dim
        if len(x_np) >= dim:
            stimulus = x_np[:dim]
        else:
            stimulus = np.pad(x_np, (0, dim - len(x_np)))
        result = self.psyche.step(stimulus=stimulus, g_daeg=g_daeg)
        meta_tuner_active = hasattr(self.optimizer, 'meta_tuner') and self.optimizer.meta_tuner is not None
        entry = {'step': self.psyche.step_count, 'loss': loss_value, 'g_daeg': g_daeg, 'consciousness': result['consciousness'], 'emotion': result['emotion'], 'daeg_state': self.psyche.daeg_state_signal(), 'meta_tuner_active': meta_tuner_active}
        self.log.append(entry)
        return entry