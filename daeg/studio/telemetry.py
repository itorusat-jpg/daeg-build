from daeg.studio.tiers import resolve_tier, require
_DAEG_ATTRS = ('current_state', 'g_daeg', 'grad_std', 'confidence', 'alpha', 'beta')

class TelemetryRecorder:

    def __init__(self, optimizer, tier: str | None=None):
        self.tier = resolve_tier(tier)
        require('Telemetry recording', 'pro', self.tier)
        self.optimizer = optimizer
        self.rows: list[dict] = []
        self._step = 0

    def record(self, loss: float) -> dict:
        self._step += 1
        row = {'step': self._step, 'loss': float(loss), 'lr': float(self.optimizer.param_groups[0]['lr'])}
        for attr in _DAEG_ATTRS:
            if hasattr(self.optimizer, attr):
                val = getattr(self.optimizer, attr)
                row[attr] = val if isinstance(val, str) else float(val)
        info = getattr(self.optimizer, 'meta_tuner_info', None)
        if info:
            row['meta_tuner'] = dict(info)
        self.rows.append(row)
        return row

    def series(self, key: str) -> list:
        return [r.get(key) for r in self.rows]

    @property
    def has_daeg_telemetry(self) -> bool:
        return bool(self.rows) and 'current_state' in self.rows[0]

    def state_transitions(self) -> list[tuple[int, str, str]]:
        out = []
        prev = None
        for r in self.rows:
            cur = r.get('current_state')
            if cur is None:
                continue
            if prev is not None and cur != prev:
                out.append((r['step'], prev, cur))
            prev = cur
        return out