import html as _html
from daeg.studio.alerts import Alert, run_all
from daeg.studio.tiers import resolve_tier, require
_STATE_COLORS = {'INIT': '#8899aa', 'LEARN': '#2e7d32', 'CONF': '#66bb6a', 'PRIDE': '#f9a825', 'OVER': '#ef6c00', 'UNCERT': '#7e57c2', 'FOOL': '#c62828', 'CURIOUS': '#0288d1', 'SURPRISE': '#d81b60', 'BALANCE': '#455a64'}
_W, _H, _PAD = (860, 180, 8)

def _polyline(values: list[float], color: str) -> str:
    pts = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(pts) < 2:
        return '<p><em>not enough data</em></p>'
    lo = min((v for _, v in pts))
    hi = max((v for _, v in pts))
    span = hi - lo or 1.0
    n = pts[-1][0] or 1
    coords = ' '.join((f'{_PAD + (_W - 2 * _PAD) * i / n:.1f},{_H - _PAD - (_H - 2 * _PAD) * (v - lo) / span:.1f}' for i, v in pts))
    return f'<svg viewBox="0 0 {_W} {_H}" style="width:100%;background:#fafafa;border:1px solid #ddd"><polyline fill="none" stroke="{color}" stroke-width="1.5" points="{coords}"/><text x="{_PAD}" y="14" font-size="11" fill="#666">min {lo:.4g} / max {hi:.4g}</text></svg>'

def _state_timeline(states: list[str | None]) -> str:
    if not states or states[0] is None:
        return ''
    n = len(states)
    rects = []
    seg_start, seg_state = (0, states[0])
    for i in range(1, n + 1):
        if i == n or states[i] != seg_state:
            x0 = _PAD + (_W - 2 * _PAD) * seg_start / n
            x1 = _PAD + (_W - 2 * _PAD) * i / n
            color = _STATE_COLORS.get(seg_state, '#999')
            rects.append(f'<rect x="{x0:.1f}" y="20" width="{max(x1 - x0, 0.5):.1f}" height="30" fill="{color}"><title>{seg_state} (steps {seg_start + 1}-{i})</title></rect>')
            if i < n:
                seg_start, seg_state = (i, states[i])
    legend = ' '.join((f'<tspan fill="{c}">&#9632;</tspan> {s}' for s, c in _STATE_COLORS.items() if s in set(states)))
    return f'''<h3>Cognitive state timeline</h3><svg viewBox="0 0 {_W} 70" style="width:100%;background:#fafafa;border:1px solid #ddd">{''.join(rects)}<text x="{_PAD}" y="64" font-size="11" fill="#333">{legend}</text></svg>'''

def _alert_table(alerts: list[Alert]) -> str:
    if not alerts:
        return '<p>&#9989; No instability alerts.</p>'
    rows = ''.join((f'<tr><td>{a.step}</td><td><b>{_html.escape(a.kind)}</b></td><td>{_html.escape(a.message)}</td></tr>' for a in alerts))
    return '<table border="1" cellpadding="4" style="border-collapse:collapse"><tr><th>step</th><th>kind</th><th>detail</th></tr>' + rows + '</table>'

def render_dashboard(rows: list[dict], title: str='DAEG Studio', tier: str | None=None) -> str:
    current = resolve_tier(tier)
    require('Dashboard rendering', 'pro', current)
    if not rows:
        raise ValueError('No telemetry rows to render')
    loss = [r.get('loss') for r in rows]
    lr = [r.get('lr') for r in rows]
    g_daeg = [r.get('g_daeg') for r in rows]
    states = [r.get('current_state') for r in rows]
    alerts = run_all(rows)
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>{_html.escape(title)}</title></head><body style='font-family:system-ui,sans-serif;max-width:900px;margin:2em auto'>", f'<h1>{_html.escape(title)}</h1>', f'<p>{len(rows)} steps recorded.</p>', '<h3>Loss</h3>', _polyline(loss, '#c62828'), '<h3>Learning rate</h3>', _polyline(lr, '#1565c0')]
    if any((v is not None for v in g_daeg)):
        parts += ['<h3>g_daeg damping factor</h3>', _polyline(g_daeg, '#2e7d32')]
    parts.append(_state_timeline(states))
    parts += ['<h3>Alerts</h3>', _alert_table(alerts), '</body></html>']
    return ''.join(parts)

def write_dashboard(rows: list[dict], path: str, title: str='DAEG Studio', tier: str | None=None) -> str:
    doc = render_dashboard(rows, title=title, tier=tier)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(doc)
    return path