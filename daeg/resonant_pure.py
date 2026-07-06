from __future__ import annotations
import torch
from daeg.core import DAEGOptimizer
from daeg.memory import DAEGMemory

class ResonantDAEGPure:

    def __init__(self, config: dict, sigma: float=1.0, alpha_ref: float=0.05, resonance_enabled: bool=True):
        cfg = dict(config)
        cfg['resonance'] = {'sigma': sigma, 'enabled': resonance_enabled}
        self._base = DAEGOptimizer(cfg)
        self._memory_r = DAEGMemory(cfg)
        self._alpha = alpha_ref
        self._enabled = resonance_enabled
        self._sigma = sigma
        self.kernel_value: float = 1.0

    def modulate_gradient(self, gradient: torch.Tensor, probs: torch.Tensor, loss: float, rhythm: float, param_id: int, x_current: torch.Tensor | None=None) -> torch.Tensor:
        g_mod = self._base.modulate_gradient(gradient, probs, loss, rhythm, param_id)
        if x_current is not None and self._enabled:
            k = self._memory_r.kernel(x_current)
            self._memory_r.update_x_ref(x_current, alpha=self._alpha)
            self.kernel_value = k
            g_mod = g_mod * k
        return g_mod

    def reset_context(self) -> None:
        self._memory_r.reset_x_ref()
        self.kernel_value = 1.0

    @property
    def resonance_info(self) -> dict:
        return {'kernel': self.kernel_value, 'sigma': self._sigma, 'alpha': self._alpha, 'enabled': self._enabled}