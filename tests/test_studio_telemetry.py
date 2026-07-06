import torch
import torch.nn as nn

from daeg.studio.telemetry import TelemetryRecorder


def _train(opt_factory, steps=30, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = opt_factory(model.parameters())
    rec = TelemetryRecorder(opt, tier="pro")
    criterion = nn.CrossEntropyLoss()
    for _ in range(steps):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
        rec.record(loss.item())
    return rec


def test_plain_adam_records_loss_and_lr():
    rec = _train(lambda p: torch.optim.Adam(p, lr=1e-3))
    assert len(rec.rows) == 30
    assert all("loss" in r and "lr" in r for r in rec.rows)
    assert not rec.has_daeg_telemetry
    assert rec.state_transitions() == []


def test_daeg_optimizer_records_rich_telemetry():
    from daeg import AdamWithDAEGModulation
    rec = _train(lambda p: AdamWithDAEGModulation(p, lr=1e-3))
    assert rec.has_daeg_telemetry
    row = rec.rows[-1]
    for key in ("current_state", "g_daeg", "grad_std", "confidence"):
        assert key in row, f"missing {key}"
    assert 0 < row["g_daeg"] <= 1.0
    # meta_tuner disabled by default -> no meta_tuner key
    assert "meta_tuner" not in row


def test_daeg_meta_tuner_params_recorded_when_enabled():
    from daeg import AdamWithDAEGModulation
    rec = _train(lambda p: AdamWithDAEGModulation(p, lr=1e-3, use_meta_tuner=True))
    assert "meta_tuner" in rec.rows[-1]
    assert "base_lr" in rec.rows[-1]["meta_tuner"]


def test_series_and_transitions():
    from daeg import AdamWithDAEGModulation
    rec = _train(lambda p: AdamWithDAEGModulation(p, lr=1e-3), steps=60)
    losses = rec.series("loss")
    assert len(losses) == 60 and all(isinstance(v, float) for v in losses)
    for step, frm, to in rec.state_transitions():
        assert frm != to
        assert 1 <= step <= 60
