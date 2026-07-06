import numpy as np
from daeg.states import DAEGState
from daeg.memory import DAEGMemory
from daeg.oscillators import PhiOscillator
from daeg.logic import PhiLogic
from daeg.meta_tuner import MetaAutoTuner

def _confidence(probs: np.ndarray, grad_norm: float, lam: float=0.7) -> float:
    eps = 1e-08
    n = probs.shape[-1]
    p = probs.mean(axis=0) if probs.ndim > 1 else probs
    H = -np.sum(p * np.log(p + eps))
    c_ent = 1.0 - H / (np.log(n) + eps)
    top2 = np.sort(p)[-2:][::-1]
    c_marg = (top2[0] - top2[1]) / (top2[0] + top2[1] + eps)
    base = lam * c_ent + (1.0 - lam) * c_marg
    corr = 0.1 * np.exp(-grad_norm)
    return float(np.clip(base + corr, 0.0, 1.0))

class FastDAEGEngine:

    def __init__(self, config: dict, total_params: int=0):
        self._cfg = config
        mr = config['meta_regulator']
        mp = config['model_params']
        rp = config['rubber_params']
        pp = config['phi_pi_params']
        st = config['states']
        mem = config['memory_system']
        tr = config.get('training', {})
        self.phi = float(mr['phi'])
        self.phi_inv = 1.0 / self.phi
        self.delta_max = float(mr['delta_max'])
        self.eta = float(mr['eta'])
        self.T_p = float(pp['T_p'])
        self.base_lr = float(mp['base_lr'])
        self.mu = float(mp['mu'])
        self.v_thresh = float(mp['vanishing_threshold'])
        self.lam_conf = float(mp['lambda_conf'])
        self.lam_r = float(rp['lambda_rubber'])
        self.lam_r_base = self.lam_r
        self.beta_r = float(rp['beta'])
        raw = np.array([self.phi, 1.0, self.phi_inv, self.phi_inv ** 2, self.phi])
        self.weights = raw / raw.sum()
        self.h_rubber = 0.0
        self._h_ema = None
        self._h_step = 0.0
        self._ema_step = None
        self._lam_step = 7.0
        self._beta_step = 0.95
        self._prev_eta = self.eta
        self._momentum = np.zeros(max(total_params, 1), dtype=np.float64)
        self.state_manager = DAEGState(theta_pride=float(st['theta_pride']), theta_fool=float(st['theta_fool']), epsilon_loss=float(st['epsilon_loss']))
        self.memory = DAEGMemory(config)
        self.oscillator = PhiOscillator(n_freqs=8, method='cantor')
        self.logic = PhiLogic()
        self.meta_tuner = MetaAutoTuner(init_lr=self.base_lr, init_eta=self.eta, init_T_p=self.T_p, init_lambda_r=self.lam_r, min_dwell=3)
        total_steps = int(tr.get('total_steps', 0))
        self.warmup_steps = int(np.floor(total_steps * self.phi_inv)) if total_steps > 0 else 0
        self.global_step = 0
        self.prev_loss = None
        self.prev_conf = None
        self.prev_gn = None
        self.auto_lambda = self.lam_r
        self.gamma_step = 1.0
        self.balance_factor = 0.0

    def _gamma_step(self) -> float:
        d = (self.eta - self._prev_eta) ** 2
        self._h_step = self._beta_step * self._h_step + (1.0 - self._beta_step) * d
        if self._ema_step is None:
            self._ema_step = max(self._h_step, 1e-09)
        self._ema_step = 0.95 * self._ema_step + 0.05 * self._h_step
        h_rel = self._h_step / (self._h_step + self._ema_step + 1e-09)
        return float(1.0 / (1.0 + self._lam_step * h_rel))

    def step(self, flat_grad: np.ndarray, probs: np.ndarray, loss: float, rhythm: float) -> np.ndarray:
        self.global_step += 1
        phase = np.exp(1j * 2 * np.pi * rhythm / self.T_p)
        c_mag = abs(1.0 + self.phi_inv + (1.0 + phase))
        raw_gn = float(np.linalg.norm(flat_grad))
        gn = raw_gn * c_mag
        loss_delta = loss - self.prev_loss if self.prev_loss is not None else 0.0
        try:
            compat = self.logic.get_dynamic_compatibility(loss_delta, 0.0, rhythm)
        except Exception:
            compat = 0.2
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, gn)
        if self.global_step <= self.warmup_steps:
            self.state_manager.current_state = 'LEARN'
        elif compat < 0.2:
            self.state_manager.current_state = 'UNCERT'
        else:
            self.state_manager.update_state_by_frequency(dom_freq, resonance)
        state_mult = self.state_manager.get_state_multiplier()
        adj = self.meta_tuner.step(self.state_manager.current_state, gn, loss)
        if adj:
            self.eta = adj['eta']
            self.T_p = adj['T_p']
            self.lam_r = adj['lambda_r']
            self.base_lr = adj['base_lr']
        gamma_step = self._gamma_step()
        self._prev_eta = self.eta
        self.gamma_step = gamma_step
        eta_eff = self.eta * gamma_step
        ref = self.prev_gn if self.prev_gn is not None else gn
        bend = (gn - ref) ** 2
        self.h_rubber = self.beta_r * self.h_rubber + (1.0 - self.beta_r) * bend
        if self._h_ema is None:
            self._h_ema = max(self.h_rubber, 1e-09)
        self._h_ema = 0.95 * self._h_ema + 0.05 * self.h_rubber
        h_rel = self.h_rubber / (self.h_rubber + self._h_ema + 1e-09)
        lam_auto = self.lam_r_base * (1.0 + self.phi * h_rel)
        eff_lam = lam_auto * (2.0 - compat)
        gamma_r = 1.0 / (1.0 + eff_lam * self.h_rubber)
        self.auto_lambda = lam_auto
        conf = _confidence(probs, gn, self.lam_conf)
        delta = self.delta_max * (1.0 - conf)
        self.memory.update_growth()
        balance = self.memory.calculate_balance(conf)
        self.balance_factor = balance
        loss_d = loss - self.prev_loss if self.prev_loss is not None else 0.0
        conf_d = conf - self.prev_conf if self.prev_conf is not None else 0.0
        m_t = float(1.0 / (1.0 + np.exp(-(self.weights[0] * conf + self.weights[1] * delta + self.weights[2] * loss_d + self.weights[3] * conf_d + self.weights[4] * rhythm))))
        m_t_r = gamma_r * m_t
        d_norm = delta / (self.delta_max + 1e-09)
        g_delta = 2.0 / (1.0 + np.exp(-3.0 * d_norm)) - 1.0
        g_meta = g_delta * (1.0 + eta_eff * (m_t_r - 0.5))
        g_total = g_meta * (1.0 + balance)
        if raw_gn < self.v_thresh:
            g_total *= self.v_thresh / (raw_gn + 1e-09)
        g_total = float(np.clip(g_total, -self.phi, self.phi))
        if self.state_manager.current_state == 'PRIDE':
            flat_grad = flat_grad * (1.0 + self.phi_inv * conf)
        if len(self._momentum) != len(flat_grad):
            self._momentum = np.zeros_like(flat_grad)
        momentum_term = self.mu * self._momentum
        self._momentum = flat_grad.copy()
        self.prev_loss = loss
        self.prev_conf = conf
        self.prev_gn = gn
        return flat_grad * g_total * state_mult + momentum_term