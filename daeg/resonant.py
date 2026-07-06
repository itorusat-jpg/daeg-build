from __future__ import annotations
import logging
import numpy as np
import torch
from daeg._constants import PHI
from daeg.memory import DAEGMemory
from daeg.hybrid import AdamWithDAEGModulation
logger = logging.getLogger(__name__)
RESONANT_CONFIG_DEFAULT = {'sigma': 1.0, 'alpha': 0.05, 'enabled': True}

class ResonantDAEG(AdamWithDAEGModulation):

    def __init__(self, params, lr: float=0.001, betas: tuple=(0.9, 0.999), eps: float=1e-08, weight_decay: float=0.0, sigma: float=1.0, alpha_ref: float=0.05, resonance_enabled: bool=True, debug: bool=False, use_meta_tuner: bool=False):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, debug=debug, use_meta_tuner=use_meta_tuner)
        self._sigma = sigma
        self._alpha_ref = alpha_ref
        self._resonance_enabled = resonance_enabled
        _mem_cfg = {'meta_regulator': {'phi': PHI, 'delta_max': 1.0, 'eta': 0.5}, 'memory_system': {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0}, 'resonance': {'sigma': sigma, 'enabled': resonance_enabled}}
        self._resonant_memory = DAEGMemory(_mem_cfg)
        self.kernel_value: float = 1.0
        self.g_resonant: float = 1.0

    def step(self, closure=None, x_current: torch.Tensor | None=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        grad_norms = []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    grad_norms.append(float(p.grad.detach().norm().item()))
        if not grad_norms:
            return loss
        grad_std = float(np.std(grad_norms)) if len(grad_norms) > 1 else 0.0
        confidence = float(1.0 / (1.0 + grad_std))
        if x_current is not None and self._resonance_enabled:
            k = self._resonant_memory.kernel(x_current)
            self._resonant_memory.update_x_ref(x_current, alpha=self._alpha_ref)
        else:
            k = 1.0
        self.kernel_value = k
        params_before = {}
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    params_before[p] = p.data.clone()
        super_loss = super().step(closure=None)
        if k < 1.0:
            for group in self.param_groups:
                for p in group['params']:
                    if p in params_before:
                        delta = p.data - params_before[p]
                        p.data = params_before[p] + k * delta
        g_daeg = getattr(self, 'g_daeg', 1.0)
        self.g_resonant = g_daeg * k
        if getattr(self, 'debug', False) or getattr(self, '_debug', False):
            logger.debug('ResonantDAEG | state=%s g_daeg=%.4f k=%.4f g_resonant=%.4f', getattr(self, 'current_state', '?'), g_daeg, k, self.g_resonant)
        return loss

    def reset_context(self) -> None:
        self._resonant_memory.reset_x_ref()
        self.kernel_value = 1.0

    @property
    def resonance_info(self) -> dict:
        return {'kernel': self.kernel_value, 'g_resonant': self.g_resonant, 'g_daeg': getattr(self, 'g_daeg', 1.0), 'state': getattr(self, 'current_state', 'UNKNOWN'), 'sigma': self._sigma, 'alpha_ref': self._alpha_ref}