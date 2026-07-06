import numpy as np
import torch
from daeg.metrics import DAEGMetrics
from daeg.states import DAEGState
from daeg.memory import DAEGMemory
from daeg.oscillators import PhiOscillator
from daeg.logic import PhiLogic
from daeg.fisher import FisherMemory, ConsolidationState
from daeg.meta_tuner import MetaAutoTuner
PHI = (1 + np.sqrt(5)) / 2
PHI_INV = 1.0 / PHI
PHI_SQ = PHI ** 2

class DAEGOptimizer:

    def __init__(self, params: dict):
        mr = params['meta_regulator']
        mp = params['model_params']
        rp = params['rubber_params']
        pp = params['phi_pi_params']
        st = params['states']
        mem = params['memory_system']
        tr = params.get('training', {})
        self.phi = float(mr['phi'])
        self.phi_inv = 1.0 / self.phi
        self.delta_max = float(mr['delta_max'])
        self.eta = float(mr['eta'])
        self.T_p = float(pp['T_p'])
        self.base_lr = float(mp['base_lr'])
        self.v_thresh = float(mp['vanishing_threshold'])
        self.mu = float(mp['mu'])
        self.lam_r = float(rp['lambda_rubber'])
        self.lam_r_base = float(rp['lambda_rubber'])
        self.beta_r = float(rp['beta'])
        self.h_rubber = 0.0
        self._h_ema = None
        self._h_step = 0.0
        self._ema_step = None
        self._lam_step = 7.0
        self._beta_step = 0.95
        self._prev_eta = self.eta
        raw = np.array([self.phi, 1.0, self.phi_inv, self.phi_inv ** 2, self.phi])
        self.weights = raw / raw.sum()
        self.metrics = DAEGMetrics(lambda_conf=float(mp['lambda_conf']))
        self.state_manager = DAEGState(theta_pride=float(st['theta_pride']), theta_fool=float(st['theta_fool']), epsilon_loss=float(st['epsilon_loss']))
        self.memory = DAEGMemory(params)
        self.oscillator = PhiOscillator(n_freqs=8, method='cantor')
        self.logic = PhiLogic()
        tau_m = max(float(mem['tau_m']), 10.0)
        self.fisher = FisherMemory(lambda_r_base=self.lam_r, tau_m=tau_m)
        self.consolidation = ConsolidationState(tau_m=tau_m)
        self.meta_tuner = MetaAutoTuner(init_lr=self.base_lr, init_eta=self.eta, init_T_p=self.T_p, init_lambda_r=self.lam_r, min_dwell=3)
        total_steps = int(tr.get('total_steps', 0))
        self.warmup_steps = int(np.floor(total_steps * self.phi_inv)) if total_steps > 0 else 0
        self.global_step = 0
        self.prev_loss = None
        self.prev_conf = None
        self.prev_grad_norm = None
        self.prev_grads: dict = {}
        self._prev_state_consol = 'BALANCE'
        self.auto_lambda = self.lam_r
        self.gamma_step = 1.0
        self.balance_factor = 0.0

    def _phi_pi(self, grad: torch.Tensor, t: float) -> torch.Tensor:
        g_c = grad.to(torch.complex64)
        phi_part = g_c + g_c / self.phi
        phase = torch.tensor(np.exp(1j * 2 * np.pi * t / self.T_p), dtype=torch.complex64)
        pi_part = g_c + g_c * phase
        return torch.abs(phi_part + pi_part)

    def _meta_reg(self, conf: float, delta: float, loss_d: float, conf_d: float, rhythm: float) -> float:
        z = self.weights[0] * conf + self.weights[1] * delta + self.weights[2] * loss_d + self.weights[3] * conf_d + self.weights[4] * rhythm
        return float(1.0 / (1.0 + np.exp(-z)))

    def _auto_rubber(self, grad_norm: float, compat: float, param_key: str) -> float:
        ref = self.prev_grad_norm if self.prev_grad_norm is not None else grad_norm
        bend = (grad_norm - ref) ** 2
        self.h_rubber = self.beta_r * self.h_rubber + (1.0 - self.beta_r) * bend
        if self._h_ema is None:
            self._h_ema = max(self.h_rubber, 1e-09)
        self._h_ema = 0.95 * self._h_ema + 0.05 * self.h_rubber
        h_rel = self.h_rubber / (self.h_rubber + self._h_ema + 1e-09)
        lam_auto = self.lam_r_base * (1.0 + self.phi * h_rel)
        lam_fisher = self.fisher.get_lambda(param_key)
        eff_lam = max(lam_auto, lam_fisher) * (2.0 - compat)
        gamma_r = 1.0 / (1.0 + eff_lam * self.h_rubber)
        self.auto_lambda = lam_auto
        return gamma_r

    def _compute_gamma_step(self) -> float:
        delta_eta = (self.eta - self._prev_eta) ** 2
        self._h_step = self._beta_step * self._h_step + (1.0 - self._beta_step) * delta_eta
        if self._ema_step is None:
            self._ema_step = max(self._h_step, 1e-09)
        self._ema_step = 0.95 * self._ema_step + 0.05 * self._h_step
        h_rel = self._h_step / (self._h_step + self._ema_step + 1e-09)
        return 1.0 / (1.0 + self._lam_step * h_rel)

    def modulate_gradient(self, gradient: torch.Tensor, probs: torch.Tensor, loss: float, rhythm: float, param_id: int) -> torch.Tensor:
        self.global_step += 1
        param_key = str(param_id)
        working_grad = self._phi_pi(gradient, rhythm)
        grad_norm = torch.norm(working_grad).item()
        loss_d_logic = loss - self.prev_loss if self.prev_loss is not None else 0.0
        try:
            compat = self.logic.get_dynamic_compatibility(loss_d_logic, 0.0, rhythm)
        except Exception:
            compat = 0.2
        compat_threshold = 0.2
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, grad_norm)
        if self.global_step <= self.warmup_steps:
            self.state_manager.current_state = 'LEARN'
        elif compat < compat_threshold:
            self.state_manager.current_state = 'UNCERT'
        else:
            self.state_manager.update_state_by_frequency(dom_freq, resonance)
        state_mult = self.state_manager.get_state_multiplier()
        tuner_adj = self.meta_tuner.step(self.state_manager.current_state, grad_norm, loss)
        if tuner_adj:
            self.eta = tuner_adj['eta']
            self.T_p = tuner_adj['T_p']
            self.lam_r = tuner_adj['lambda_r']
            self.base_lr = tuner_adj['base_lr']
        gamma_step = self._compute_gamma_step()
        self._prev_eta = self.eta
        self.gamma_step = gamma_step
        eta_eff = self.eta * gamma_step
        state_changed = self.state_manager.current_state != self._prev_state_consol
        self._prev_state_consol = self.state_manager.current_state
        self.consolidation.update(grad_norm, state_changed)
        gamma_r = self._auto_rubber(grad_norm, compat, param_key)
        conf = float(self.metrics.get_bayesian_confidence(probs, grad_norm))
        delta = self.delta_max * (1.0 - conf)
        self.memory.update_growth()
        balance = self.memory.calculate_balance(conf)
        self.balance_factor = balance
        loss_d = loss - self.prev_loss if self.prev_loss is not None else 0.0
        conf_d = conf - self.prev_conf if self.prev_conf is not None else 0.0
        m_t = self._meta_reg(conf, delta, loss_d, conf_d, rhythm)
        m_t_r = gamma_r * m_t
        d_norm = delta / (self.delta_max + 1e-09)
        g_delta = 2.0 / (1.0 + np.exp(-3.0 * d_norm)) - 1.0
        g_meta = g_delta * (1.0 + eta_eff * (m_t_r - 0.5))
        g_total = g_meta * (1.0 + balance)
        raw_gn = torch.norm(gradient).item()
        if raw_gn < self.v_thresh:
            g_total *= self.v_thresh / (raw_gn + 1e-09)
        g_total = float(np.clip(g_total, -self.phi, self.phi))
        if self.state_manager.current_state == 'PRIDE':
            gradient = gradient * (1.0 + self.phi_inv * conf)
        prev_grad = self.prev_grads.get(param_id, torch.zeros_like(gradient))
        momentum_term = self.mu * prev_grad
        self.prev_grads[param_id] = gradient.detach().clone()
        self.prev_loss = loss
        self.prev_conf = conf
        self.prev_grad_norm = grad_norm
        return gradient * g_total * state_mult + momentum_term

    def get_consolidation_penalty(self, param_key: str, weight_tensor: torch.Tensor) -> 'torch.Tensor | None':
        if not (self.consolidation.is_active and self.fisher.has_snapshot):
            return None
        w_np = weight_tensor.detach().cpu().numpy()
        pen = self.fisher.get_penalty(param_key, w_np)
        return torch.tensor(pen, dtype=weight_tensor.dtype, device=weight_tensor.device).reshape(weight_tensor.shape)

    def accumulate_fisher(self, grads_dict: dict) -> None:
        self.fisher.accumulate(grads_dict)

    def finalise_task(self, weights_dict: dict) -> None:
        self.fisher.finalise()
        self.fisher.snapshot_weights(weights_dict)
        self.fisher.reset_accumulation()