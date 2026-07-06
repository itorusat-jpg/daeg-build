from __future__ import annotations

class Continuum:

    def __init__(self, alpha0: float=0.5, beta0: float=0.5, alpha_th: float=0.8, eps: float=1e-08):
        if not (0.0 <= alpha0 <= 1.0 and 0.0 <= beta0 <= 1.0):
            raise ValueError('alpha0 and beta0 must be in [0, 1]')
        if abs(alpha0 + beta0 - 1.0) > 1e-06:
            raise ValueError('alpha0 + beta0 must equal 1.0')
        self.alpha = float(alpha0)
        self.beta = float(beta0)
        self.alpha_th = float(alpha_th)
        self.eps = float(eps)
        self.P: float = 0.0
        self._step = 0

    def update(self, A: float, I: float) -> tuple[float, float]:
        A = float(A)
        I = float(I)
        self.alpha = A / (A + self.P + self.eps)
        self.beta = 1.0 - self.alpha
        self.P = self.beta * self.P + (1.0 - self.beta) * I
        self._step += 1
        return (self.alpha, self.beta)

    def predict_transition(self, dalpha_dt: float) -> float:
        if dalpha_dt <= 0:
            return float('inf')
        return (self.alpha_th - self.alpha) / dalpha_dt

    def is_balanced(self, tolerance: float=0.1) -> bool:
        return abs(self.alpha - 0.5) <= tolerance

    def reset(self) -> None:
        self.P = 0.0
        self.alpha = 0.5
        self.beta = 0.5
        self._step = 0

    def state_dict(self) -> dict:
        return {'alpha': self.alpha, 'beta': self.beta, 'P': self.P, 'alpha_th': self.alpha_th, 'step': self._step}

    def load_state_dict(self, d: dict) -> None:
        self.alpha = float(d['alpha'])
        self.beta = float(d['beta'])
        self.P = float(d['P'])
        self.alpha_th = float(d['alpha_th'])
        self._step = int(d['step'])

    def __repr__(self) -> str:
        return f'Continuum(alpha={self.alpha:.3f}, beta={self.beta:.3f}, P={self.P:.3f}, step={self._step})'