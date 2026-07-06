import pytest
import torch.nn as nn
import torch

from daeg.studio.tiers import TierError, resolve_tier, require
from daeg.studio.telemetry import TelemetryRecorder
from daeg.studio.dashboard import render_dashboard
from daeg.studio.continual import run_benchmark


def test_resolve_explicit_wins_over_env(monkeypatch):
    monkeypatch.setenv("DAEG_STUDIO_TIER", "enterprise")
    assert resolve_tier("pro") == "pro"


def test_resolve_env_fallback(monkeypatch):
    monkeypatch.setenv("DAEG_STUDIO_TIER", "pro")
    assert resolve_tier() == "pro"


def test_resolve_default_free(monkeypatch):
    monkeypatch.delenv("DAEG_STUDIO_TIER", raising=False)
    assert resolve_tier() == "free"


def test_unknown_tier_rejected():
    with pytest.raises(ValueError):
        resolve_tier("platinum")


def test_require_ordering():
    require("x", "pro", "enterprise")  # higher tier passes
    with pytest.raises(TierError):
        require("x", "enterprise", "pro")


def test_telemetry_blocked_on_free():
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters())
    with pytest.raises(TierError):
        TelemetryRecorder(opt, tier="free")


def test_dashboard_blocked_on_free():
    with pytest.raises(TierError):
        render_dashboard([{"step": 1, "loss": 1.0, "lr": 1e-3}], tier="free")


def test_continual_blocked_on_pro():
    with pytest.raises(TierError):
        run_benchmark(lambda p: torch.optim.Adam(p), tier="pro")
