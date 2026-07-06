import numpy as np
PHI = 1.61803398875
PHI_INV = 1.0 / PHI
PHI_SQ = PHI ** 2
PHI_INV2 = PHI_INV ** 2
LR_BOUNDS = (1e-05, 0.01)
ETA_BOUNDS = (0.01, 2.0)
TP_BOUNDS = (1.0, 1000.0)
LAMBDA_BOUNDS = (0.1, PHI_SQ)

def _clamp(val, lo, hi):
    return max(lo, min(hi, val))

class MetaAutoTuner:

    def __init__(self, init_lr: float=0.001, init_eta: float=0.5, init_T_p: float=100.0, init_lambda_r: float=1.0, min_dwell: int=3, min_dwell_lr: int=8, verbose: bool=False):
        self.base_lr = float(init_lr)
        self.eta = float(init_eta)
        self.T_p = float(init_T_p)
        self.lambda_r = float(init_lambda_r)
        self.min_dwell = int(min_dwell)
        self.min_dwell_lr = int(min_dwell_lr)
        self._cooldown = int(np.ceil(PHI_SQ))
        self._cooldown_left = 0
        self._state_dwell = 0
        self._last_state = None
        self._tune_history = []
        self._step = 0
        self.verbose = verbose
        self._loss_ema = None
        self._loss_ema_alpha = PHI_INV2

    def step(self, state: str, grad_norm: float, loss: float) -> dict | None:
        self._step += 1
        if self._loss_ema is None:
            self._loss_ema = loss
        else:
            self._loss_ema = self._loss_ema_alpha * loss + (1.0 - self._loss_ema_alpha) * self._loss_ema
        if state == self._last_state:
            self._state_dwell += 1
        else:
            self._state_dwell = 1
            self._last_state = state
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            return None
        if self._state_dwell < self.min_dwell:
            return None
        adj = self._compute_adjustment(state, grad_norm, loss)
        if adj is None:
            return None
        self.base_lr = _clamp(self.base_lr * adj.get('lr_scale', 1.0), *LR_BOUNDS)
        self.eta = _clamp(self.eta + adj.get('eta_delta', 0.0), *ETA_BOUNDS)
        self.T_p = _clamp(self.T_p * adj.get('T_p_scale', 1.0), *TP_BOUNDS)
        self.lambda_r = _clamp(self.lambda_r * adj.get('lr_scale_r', 1.0), *LAMBDA_BOUNDS)
        self._cooldown_left = self._cooldown
        self._state_dwell = 0
        result = {'base_lr': self.base_lr, 'eta': self.eta, 'T_p': self.T_p, 'lambda_r': self.lambda_r, 'trigger': state, 'step': self._step}
        self._tune_history.append(result)
        if self.verbose:
            print(f'  [MetaTuner] step={self._step} state={state} lr={self.base_lr:.6f} eta={self.eta:.4f} T_p={self.T_p:.2f} lam_r={self.lambda_r:.4f}')
        return result

    def get_params(self) -> dict:
        return {'base_lr': self.base_lr, 'eta': self.eta, 'T_p': self.T_p, 'lambda_r': self.lambda_r}

    def get_history(self) -> list:
        return self._tune_history.copy()

    def get_summary(self) -> dict:
        if not self._tune_history:
            return {'n_events': 0}
        triggers = [e['trigger'] for e in self._tune_history]
        from collections import Counter
        return {'n_events': len(self._tune_history), 'trigger_counts': dict(Counter(triggers)), 'lr_final': self.base_lr, 'eta_final': self.eta, 'T_p_final': self.T_p, 'lambda_r_final': self.lambda_r}

    def _compute_adjustment(self, state: str, grad_norm: float, loss: float) -> dict | None:
        loss_trend = loss - self._loss_ema if self._loss_ema else 0.0
        if state == 'UNCERT':
            return {'T_p_scale': PHI_INV, 'eta_delta': PHI_INV2}
        elif state == 'SURPRISE':
            return {'lr_scale_r': PHI}
        elif state == 'PRIDE':
            return {'eta_delta': -PHI_INV2}
        elif state == 'FOOL':
            if self._state_dwell < self.min_dwell_lr:
                return None
            return {'lr_scale': PHI}
        elif state == 'INIT' and loss_trend > 0:
            return {'T_p_scale': PHI}
        elif state == 'OVER':
            return {'eta_delta': -PHI_INV}
        elif state == 'CURIOUS' and self._state_dwell > self.min_dwell * 2:
            return {'eta_delta': -PHI_INV2}
        return None