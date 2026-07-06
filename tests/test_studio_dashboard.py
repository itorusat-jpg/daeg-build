import os

import torch
import torch.nn as nn

from daeg.studio.telemetry import TelemetryRecorder
from daeg.studio.dashboard import render_dashboard, write_dashboard


def _daeg_rows(steps=40):
    from daeg import AdamWithDAEGModulation
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    rec = TelemetryRecorder(opt, tier="pro")
    criterion = nn.CrossEntropyLoss()
    for _ in range(steps):
        x = torch.randn(8, 16)
        opt.zero_grad()
        loss = criterion(model(x), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()
        rec.record(loss.item())
    return rec.rows


def test_render_full_daeg_dashboard():
    doc = render_dashboard(_daeg_rows(), title="Test Run", tier="pro")
    assert doc.startswith("<!doctype html>")
    assert "Test Run" in doc
    assert "Loss" in doc and "Learning rate" in doc
    assert "g_daeg damping factor" in doc
    assert "Cognitive state timeline" in doc
    assert "<svg" in doc
    # standalone: no external resources
    assert "http://" not in doc and "https://" not in doc
    assert "<script" not in doc


def test_render_plain_adam_dashboard_degrades():
    rows = [{"step": i + 1, "loss": 1.0 / (i + 1), "lr": 1e-3} for i in range(20)]
    doc = render_dashboard(rows, tier="pro")
    assert "Loss" in doc
    assert "g_daeg" not in doc
    assert "Cognitive state timeline" not in doc


def test_write_dashboard(tmp_path):
    rows = [{"step": i + 1, "loss": 1.0, "lr": 1e-3} for i in range(5)]
    path = write_dashboard(rows, str(tmp_path / "dash.html"), tier="pro")
    assert os.path.exists(path)
    with open(path, encoding="utf-8") as f:
        assert "<!doctype html>" in f.read()


def test_empty_rows_rejected():
    import pytest
    with pytest.raises(ValueError):
        render_dashboard([], tier="pro")


def test_alerts_shown_in_dashboard():
    rows = [{"step": i + 1, "loss": 1.0, "lr": 1e-3} for i in range(15)]
    rows.append({"step": 16, "loss": 9.0, "lr": 1e-3})  # spike
    doc = render_dashboard(rows, tier="pro")
    assert "loss_spike" in doc
