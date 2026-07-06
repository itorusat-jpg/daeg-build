from daeg.studio.alerts import (
    detect_loss_spikes, detect_lr_jumps, detect_state_thrash, run_all,
)


def _rows(losses=None, lrs=None, states=None):
    n = max(len(x) for x in (losses, lrs, states) if x is not None)
    losses = losses or [1.0] * n
    lrs = lrs or [1e-3] * n
    rows = []
    for i in range(n):
        r = {"step": i + 1, "loss": losses[i], "lr": lrs[i]}
        if states is not None:
            r["current_state"] = states[i]
        rows.append(r)
    return rows


def test_loss_spike_detected_after_warmup():
    losses = [1.0] * 15 + [5.0] + [1.0] * 5   # 5x spike at step 16
    alerts = detect_loss_spikes(_rows(losses=losses))
    assert len(alerts) == 1
    assert alerts[0].step == 16
    assert alerts[0].kind == "loss_spike"


def test_loss_spike_in_warmup_ignored():
    losses = [1.0, 8.0] + [1.0] * 10          # spike at step 2: warmup
    assert detect_loss_spikes(_rows(losses=losses)) == []


def test_smooth_loss_no_alerts():
    losses = [1.0 / (1 + 0.05 * i) for i in range(50)]
    assert detect_loss_spikes(_rows(losses=losses)) == []


def test_lr_jump_detected():
    lrs = [1e-3] * 10 + [1.7e-3] + [1.7e-3] * 5
    alerts = detect_lr_jumps(_rows(lrs=lrs))
    assert len(alerts) == 1 and alerts[0].kind == "lr_jump"
    assert alerts[0].step == 11


def test_lr_smooth_decay_no_alerts():
    lrs = [1e-3 * (0.99 ** i) for i in range(50)]
    assert detect_lr_jumps(_rows(lrs=lrs)) == []


def test_state_thrash_detected():
    states = ["LEARN", "FOOL"] * 15           # transition every step
    alerts = detect_state_thrash(_rows(states=states))
    assert len(alerts) == 1 and alerts[0].kind == "state_thrash"


def test_stable_states_no_thrash():
    states = ["LEARN"] * 20 + ["CONF"] * 20
    assert detect_state_thrash(_rows(states=states)) == []


def test_no_states_no_thrash():
    assert detect_state_thrash(_rows(losses=[1.0] * 10)) == []


def test_run_all_sorted():
    losses = [1.0] * 15 + [5.0] + [1.0] * 14
    lrs = [1e-3] * 20 + [1e-2] + [1e-2] * 9
    alerts = run_all(_rows(losses=losses, lrs=lrs))
    assert [a.kind for a in alerts] == ["loss_spike", "lr_jump"]
    assert alerts[0].step < alerts[1].step
