"""
tests/test_psyche_optimizer_integration.py

End-to-end integration: verifies that ResonantDAEG's g_daeg signal
actually flows into PsycheHypernetwork through PsycheCallback, and
that the psyche's returned state is a valid DAEG state label.

This closes a real gap: PsycheCallback was implemented and exported
from daeg/__init__.py, but nothing tested it working together with
a real optimizer on a real training loop.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import numpy as np

from daeg import (
    AdamWithDAEGModulation,
    ResonantDAEG,
    PsycheHypernetwork,
    PsycheConfig,
    PsycheCallback,
)

VALID_STATES = {"PRIDE", "OVER", "FOOL", "UNCERT", "BALANCE", "LEARN"}


def make_model():
    torch.manual_seed(0)
    return nn.Linear(16, 4)


def test_callback_receives_real_g_daeg_from_resonant_optimizer():
    model = make_model()
    optimizer = ResonantDAEG(model.parameters(), lr=1e-3)
    psyche = PsycheHypernetwork(PsycheConfig(dim=8))
    callback = PsycheCallback(psyche, optimizer)

    entries = []
    for _ in range(10):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))
        optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        optimizer.step(x_current=x)
        entries.append(callback.on_step_end(x, float(loss)))

    # g_daeg values must be real floats in the optimizer's valid range,
    # not a stub/default constant across every step.
    g_values = [e["g_daeg"] for e in entries]
    assert all(0.0 < g <= 1.0 for g in g_values)
    assert len(set(round(g, 3) for g in g_values)) > 1, (
        "g_daeg was identical every step — callback likely not receiving "
        "the live optimizer signal"
    )


def test_callback_receives_real_g_daeg_from_hybrid_optimizer():
    """Same integration, but with the simpler AdamWithDAEGModulation optimizer."""
    model = make_model()
    optimizer = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    psyche = PsycheHypernetwork(PsycheConfig(dim=8))
    callback = PsycheCallback(psyche, optimizer)

    for _ in range(10):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))
        optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        optimizer.step()
        entry = callback.on_step_end(x, float(loss))
        assert 0.0 < entry["g_daeg"] <= 1.0


def test_daeg_state_signal_valid_after_integration():
    model = make_model()
    optimizer = ResonantDAEG(model.parameters(), lr=1e-3)
    psyche = PsycheHypernetwork(PsycheConfig(dim=8))
    callback = PsycheCallback(psyche, optimizer)

    for _ in range(15):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))
        optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        optimizer.step(x_current=x)
        entry = callback.on_step_end(x, float(loss))
        assert entry["daeg_state"] in VALID_STATES


def test_meta_tuner_flag_reflects_optimizer_config():
    """
    meta_tuner_active must be False when the optimizer wasn't built with
    use_meta_tuner=True, and True when it was. Now tested against the
    real AdamWithDAEGModulation(use_meta_tuner=...) flag, not a stand-in,
    since MetaAutoTuner integration was merged into this package.
    """
    model_a = make_model()
    opt_a = AdamWithDAEGModulation(model_a.parameters(), lr=1e-3, use_meta_tuner=False)
    psyche_a = PsycheHypernetwork(PsycheConfig(dim=8))
    cb_a = PsycheCallback(psyche_a, opt_a)

    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    opt_a.zero_grad()
    loss = nn.CrossEntropyLoss()(model_a(x), y)
    loss.backward()
    opt_a.step()
    entry_a = cb_a.on_step_end(x, float(loss))
    assert entry_a["meta_tuner_active"] is False

    model_b = make_model()
    opt_b = AdamWithDAEGModulation(model_b.parameters(), lr=1e-3, use_meta_tuner=True)
    psyche_b = PsycheHypernetwork(PsycheConfig(dim=8))
    cb_b = PsycheCallback(psyche_b, opt_b)

    opt_b.zero_grad()
    loss_b = nn.CrossEntropyLoss()(model_b(x), y)
    loss_b.backward()
    opt_b.step()
    entry_b = cb_b.on_step_end(x, float(loss_b))
    assert entry_b["meta_tuner_active"] is True


def test_callback_log_matches_step_count():
    model = make_model()
    optimizer = ResonantDAEG(model.parameters(), lr=1e-3)
    psyche = PsycheHypernetwork(PsycheConfig(dim=8))
    callback = PsycheCallback(psyche, optimizer)

    n_steps = 12
    for _ in range(n_steps):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))
        optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        optimizer.step(x_current=x)
        callback.on_step_end(x, float(loss))

    assert len(callback.log) == n_steps
    assert psyche.step_count == n_steps


def test_no_nan_across_full_integration_loop():
    model = make_model()
    optimizer = ResonantDAEG(model.parameters(), lr=1e-3)
    psyche = PsycheHypernetwork(PsycheConfig(dim=8))
    callback = PsycheCallback(psyche, optimizer)

    for _ in range(30):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))
        optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        optimizer.step(x_current=x)
        entry = callback.on_step_end(x, float(loss))
        assert np.isfinite(entry["g_daeg"])
        assert np.isfinite(entry["consciousness"])

    for p in model.parameters():
        assert not torch.isnan(p).any()
