import math
import numpy as np
import torch
import warnings
PHI = (1 + math.sqrt(5)) / 2
PHI_INV = 1.0 / PHI

class DAEGMemory:

    def __init__(self, params: dict):
        mr = params['meta_regulator']
        mem = params['memory_system']
        res = params.get('resonance', {})
        self.phi = float(mr['phi'])
        self.m_0 = float(mem['m_0'])
        self.xi = float(mem['xi'])
        self.t_0 = float(mem['t_0'])
        raw_tau = float(mem['tau_m'])
        if raw_tau < 10.0:
            warnings.warn(f'DAEGMemory: tau_m={raw_tau} < 10 — clamped to 10.', RuntimeWarning, stacklevel=2)
        self.tau_m = max(raw_tau, 10.0)
        self.current_step = 0
        self.memory_volume = self.m_0
        self.sigma = float(res.get('sigma', 1.0))
        self.enabled = bool(res.get('enabled', True))
        self.x_ref = None
    _MAX_GROWTH_EXPONENT = 700.0

    def update_growth(self) -> float:
        self.current_step += 1
        exponent = np.floor(self.current_step / self.tau_m)
        exponent = min(exponent, self._MAX_GROWTH_EXPONENT)
        self.memory_volume = self.m_0 * self.phi ** exponent
        return self.memory_volume

    def calculate_balance(self, confidence: float) -> float:
        if confidence <= 0.0 or not np.isfinite(confidence):
            return PHI_INV
        if not np.isfinite(self.memory_volume):
            return PHI_INV
        ratio = self.memory_volume / confidence
        factor = self.xi * (ratio / self.phi)
        if not np.isfinite(factor):
            return PHI_INV
        return min(factor, PHI_INV)

    def at_update_point(self) -> bool:
        return self.current_step % int(self.tau_m) == 0

    def kernel(self, x_current: torch.Tensor) -> float:
        if not self.enabled or self.x_ref is None:
            return 1.0
        x_curr = x_current.detach().float()
        x_ref = self.x_ref.float()
        if x_curr.dim() > 1:
            x_curr = x_curr.mean(dim=0)
        if x_ref.dim() > 1:
            x_ref = x_ref.mean(dim=0)
        min_len = min(x_curr.numel(), x_ref.numel())
        x_curr = x_curr.flatten()[:min_len]
        x_ref = x_ref.flatten()[:min_len]
        dist_sq = float(torch.norm(x_curr - x_ref).item() ** 2)
        k = math.exp(-dist_sq / (2.0 * self.sigma ** 2))
        return k

    def update_x_ref(self, x_current: torch.Tensor, alpha: float=0.05) -> None:
        if not self.enabled:
            return
        x_new = x_current.detach().float()
        if x_new.dim() > 1:
            x_new = x_new.mean(dim=0)
        if self.x_ref is None:
            self.x_ref = x_new.clone()
        else:
            x_ref_f = self.x_ref.float()
            min_len = min(x_new.numel(), x_ref_f.numel())
            self.x_ref = (1.0 - alpha) * x_ref_f.flatten()[:min_len] + alpha * x_new.flatten()[:min_len]

    def reset_x_ref(self) -> None:
        self.x_ref = None