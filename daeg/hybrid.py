from __future__ import annotations
import logging
import math
import numpy as np
import torch
from torch.optim import Optimizer
from daeg._constants import PHI, PHI_INV
from daeg.continuum import Continuum
from daeg.oscillators import PhiOscillator
from daeg.states import DAEGState
from daeg.meta_tuner import MetaAutoTuner
logger = logging.getLogger(__name__)
STATE_DAMPING = {'INIT': 0.85, 'LEARN': 0.95, 'CONF': 0.97, 'PRIDE': 0.9, 'OVER': 0.6, 'UNCERT': 0.75, 'FOOL': 0.15, 'CURIOUS': 0.92, 'SURPRISE': 0.55, 'BALANCE': 1.0}

class AdamWithDAEGModulation(Optimizer):

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False, debug=False, use_meta_tuner=False):
        if lr < 0.0:
            raise ValueError(f'Invalid learning rate: {lr}')
        if eps < 0.0:
            raise ValueError(f'Invalid epsilon value: {eps}')
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f'Invalid beta parameter at index 0: {betas[0]}')
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f'Invalid beta parameter at index 1: {betas[1]}')
        if weight_decay < 0.0:
            raise ValueError(f'Invalid weight_decay value: {weight_decay}')
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)
        super().__init__(params, defaults)
        self.debug = debug
        self.phi = PHI
        self.phi_inv = PHI_INV
        self.T_p = 12.0
        self.continuum = Continuum()
        self.state_manager = DAEGState()
        self.oscillator = PhiOscillator(n_freqs=8, method='cantor')
        if use_meta_tuner:
            self.meta_tuner = MetaAutoTuner(init_lr=lr, init_eta=0.5, init_T_p=12.0, init_lambda_r=1.0, min_dwell=3)
        else:
            self.meta_tuner = None
        self.lam_r_base = 0.5
        self.beta_r = 0.9
        self.h_rubber = 0.0
        self._h_ema = None
        self._step_count = 0
        self.prev_grad_norm = None
        self._force_g_daeg: float | None = None
        self.alpha = self.continuum.alpha
        self.beta = self.continuum.beta
        self.current_state = self.state_manager.current_state
        self.grad_std = 0.0
        self.confidence = 1.0
        self.g_daeg = 1.0

    def _phi_pi(self, grad: torch.Tensor, t: float) -> torch.Tensor:
        g_c = grad.to(torch.complex64)
        phi_part = g_c + g_c / self.phi
        phase = torch.tensor(np.exp(1j * 2 * np.pi * t / self.T_p), dtype=torch.complex64)
        pi_part = g_c + g_c * phase
        return torch.abs(phi_part + pi_part)

    def _auto_rubber(self, grad_norm: float) -> float:
        ref = self.prev_grad_norm if self.prev_grad_norm is not None else grad_norm
        bend = (grad_norm - ref) ** 2
        self.h_rubber = self.beta_r * self.h_rubber + (1.0 - self.beta_r) * bend
        if self._h_ema is None:
            self._h_ema = max(self.h_rubber, 1e-09)
        self._h_ema = 0.95 * self._h_ema + 0.05 * self.h_rubber
        h_rel = self.h_rubber / (self.h_rubber + self._h_ema + 1e-09)
        lam = self.lam_r_base * (1.0 + self.phi * h_rel)
        return 1.0 / (1.0 + lam * self.h_rubber)

    def _compute_g_daeg(self, total_norm: float) -> float:
        state_damp = STATE_DAMPING.get(self.current_state, 1.0)
        gamma_r = self._auto_rubber(total_norm)
        continuum_term = self.continuum.alpha
        raw = state_damp * gamma_r * continuum_term
        g_daeg = float(min(raw, 1.0))
        g_daeg = max(g_daeg, 1e-06)
        return g_daeg

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        grad_norms: list[float] = []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    grad_norms.append(float(torch.norm(p.grad).item()))
        total_norm = float(np.sqrt(sum((g * g for g in grad_norms)))) if grad_norms else 0.0
        self.grad_std = float(np.std(grad_norms)) if len(grad_norms) > 1 else 0.0
        rel_std = self.grad_std / (total_norm + 1e-09)
        confidence = float(1.0 / (1.0 + rel_std))
        self.confidence = confidence
        rhythm = self._step_count % 100 / 100.0
        dom_freq, resonance = self.oscillator.get_current_state(rhythm, total_norm)
        self.state_manager.update_state_by_frequency(dom_freq, resonance)
        self.current_state = self.state_manager.current_state
        self.alpha, self.beta = self.continuum.update(A=total_norm, I=confidence)
        if self._force_g_daeg is not None:
            self.g_daeg = float(self._force_g_daeg)
        else:
            self.g_daeg = self._compute_g_daeg(total_norm)
        self.prev_grad_norm = total_norm
        if self.meta_tuner is not None:
            loss_val = float(loss.item()) if loss is not None else float(self.confidence)
            tuner_adj = self.meta_tuner.step(self.current_state, self.grad_std, loss_val)
            if tuner_adj and 'base_lr' in tuner_adj:
                new_lr = tuner_adj['base_lr']
                for group in self.param_groups:
                    group['lr'] = new_lr
        if self.debug:
            logger.debug('DAEG step=%d state=%s alpha=%.4f beta=%.4f confidence=%.4f g_daeg=%.6f', self._step_count, self.current_state, self.alpha, self.beta, self.confidence, self.g_daeg)
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr = group['lr']
            eps = group['eps']
            weight_decay = group['weight_decay']
            amsgrad = group['amsgrad']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamWithDAEGModulation does not support sparse gradients')
                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)
                    if amsgrad:
                        state['max_exp_avg_sq'] = torch.zeros_like(p)
                exp_avg, exp_avg_sq = (state['exp_avg'], state['exp_avg_sq'])
                state['step'] += 1
                t = state['step']
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                if amsgrad:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                    torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    denom = (max_exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                else:
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                step_size = lr / bias_correction1
                p.addcdiv_(exp_avg, denom, value=-step_size * self.g_daeg)
        return loss

    @property
    def meta_tuner_info(self) -> dict:
        if self.meta_tuner is None:
            return {}
        return self.meta_tuner.get_params()

    def telemetry_snapshot(self) -> dict:
        return {'step': self._step_count, 'alpha': float(self.alpha), 'beta': float(self.beta), 'current_state': self.current_state, 'grad_std': float(self.grad_std), 'confidence': float(self.confidence), 'g_daeg': float(self.g_daeg)}

def drop_in_replace(optimizer: torch.optim.Adam, debug: bool=False) -> AdamWithDAEGModulation:
    groups = optimizer.param_groups
    first = groups[0]
    new_opt = AdamWithDAEGModulation([{'params': g['params']} for g in groups], lr=first['lr'], betas=first['betas'], eps=first['eps'], weight_decay=first['weight_decay'], amsgrad=first.get('amsgrad', False), debug=debug)
    for new_g, old_g in zip(new_opt.param_groups, groups):
        for k in ('lr', 'betas', 'eps', 'weight_decay', 'amsgrad'):
            if k in old_g:
                new_g[k] = old_g[k]
    return new_opt
STATE_LR_MULTIPLIER = {'INIT': 0.8, 'LEARN': 1.2, 'CONF': 1.1, 'PRIDE': 1.3, 'OVER': 0.7, 'UNCERT': 0.9, 'FOOL': 0.5, 'CURIOUS': 1.4, 'SURPRISE': 1.5, 'BALANCE': 1.0}

class HybridLRScheduler:

    def __init__(self, optimizer: AdamWithDAEGModulation, multipliers: dict | None=None):
        self.optimizer = optimizer
        self.multipliers = dict(multipliers) if multipliers else dict(STATE_LR_MULTIPLIER)
        self.base_lrs = [g['lr'] for g in optimizer.param_groups]
        self._last_lr = list(self.base_lrs)

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def state_multiplier(self) -> float:
        state = getattr(self.optimizer, 'current_state', 'BALANCE')
        return self.multipliers.get(state, 1.0)

    def step(self) -> None:
        mult = self.state_multiplier()
        new_lrs = []
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            lr = base * mult
            group['lr'] = lr
            new_lrs.append(lr)
        self._last_lr = new_lrs