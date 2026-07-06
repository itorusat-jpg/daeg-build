import numpy as np
PHI = 1.61803398875
PHI_INV = 1.0 / PHI
PHI_SQ = PHI ** 2

class FisherMemory:

    def __init__(self, lambda_r_base=1.0, tau_m=100):
        self.lambda_r_base = float(lambda_r_base)
        self.tau_m = max(float(tau_m), 10.0)
        self.n_consolidate = int(np.floor(self.tau_m * PHI_INV))
        self._accum: dict[str, np.ndarray] = {}
        self._n_accum: int = 0
        self.fisher_norm: dict[str, float] = {}
        self.theta_A: dict[str, np.ndarray] = {}
        self.has_snapshot: bool = False

    def accumulate(self, grads: dict):
        for key, g in grads.items():
            g_flat = np.asarray(g, dtype=np.float64).ravel()
            if key not in self._accum:
                self._accum[key] = np.zeros_like(g_flat)
            self._accum[key] += g_flat ** 2
        self._n_accum += 1

    def finalise(self):
        if self._n_accum == 0:
            return
        for key in self._accum:
            f_raw = self._accum[key] / self._n_accum
            f_scalar = float(np.sqrt(np.mean(f_raw ** 2)))
            self.fisher_norm[key] = f_scalar
        if self.fisher_norm:
            f_max = max(self.fisher_norm.values()) + 1e-09
            for key in self.fisher_norm:
                self.fisher_norm[key] /= f_max

    def snapshot_weights(self, params: dict):
        self.theta_A = {k: v.copy() for k, v in params.items()}
        self.has_snapshot = True

    def reset_accumulation(self):
        self._accum = {}
        self._n_accum = 0

    def get_lambda(self, param_key: str) -> float:
        if not self.has_snapshot:
            return self.lambda_r_base
        f = self.fisher_norm.get(param_key, 0.0)
        return self.lambda_r_base * (1.0 + PHI * f)

    def get_penalty(self, param_key: str, theta_current: np.ndarray) -> np.ndarray:
        if not self.has_snapshot or param_key not in self.theta_A:
            return np.zeros_like(theta_current)
        f = self.fisher_norm.get(param_key, 0.0)
        diff = (theta_current - self.theta_A[param_key]).ravel()
        return (PHI_INV * f * diff).reshape(theta_current.shape)

    def get_protection_summary(self) -> dict:
        if not self.fisher_norm:
            return {}
        vals = list(self.fisher_norm.values())
        return {'n_params': len(vals), 'f_mean': float(np.mean(vals)), 'f_max': float(np.max(vals)), 'high_prot_pct': float(np.mean(np.array(vals) > 0.5) * 100), 'lambda_r_range': (self.lambda_r_base, float(self.lambda_r_base * PHI_SQ))}

class ConsolidationState:

    def __init__(self, tau_m: float=100.0):
        self.n_consolidate = int(np.floor(max(tau_m, 10.0) * PHI_INV))
        self._active = False
        self._steps_remaining = 0
        self._rolling_gn = 0.0
        self._boundary_count = 0
        self._boundary_thresh = 2

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def steps_remaining(self) -> int:
        return self._steps_remaining

    def update(self, grad_norm: float, state_changed: bool) -> bool:
        self._rolling_gn = PHI_INV * self._rolling_gn + (1.0 - PHI_INV) * grad_norm
        triggered = False
        if self._active:
            self._steps_remaining -= 1
            if self._steps_remaining <= 0:
                self._active = False
        else:
            gn_spike = self._rolling_gn > 1e-06 and grad_norm > PHI * self._rolling_gn
            boundary_signal = gn_spike or state_changed
            if boundary_signal:
                self._boundary_count += 1
            else:
                self._boundary_count = max(0, self._boundary_count - 1)
            if self._boundary_count >= self._boundary_thresh:
                self._active = True
                self._steps_remaining = self.n_consolidate
                self._boundary_count = 0
                triggered = True
        return triggered

    def get_status(self) -> dict:
        return {'consolidation_active': self._active, 'steps_remaining': self._steps_remaining, 'n_consolidate': self.n_consolidate, 'rolling_gn': round(self._rolling_gn, 6), 'boundary_count': self._boundary_count}