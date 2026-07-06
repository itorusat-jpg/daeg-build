import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
import torch.nn as nn
from daeg.hybrid import AdamWithDAEGModulation

def test_import():
    from daeg import AdamWithDAEGModulation
    assert AdamWithDAEGModulation is not None

def test_step():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    x = torch.randn(4, 8)
    opt.zero_grad()
    nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,))).backward()
    opt.step()
    assert hasattr(opt, 'g_daeg')
    assert 0 < opt.g_daeg <= 1.0

def test_loss_decreases():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(50):
        x = torch.randn(16, 16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (16,)))
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5


# ── MetaAutoTuner integration ────────────────────────────────────────────────

def test_meta_tuner_disabled_by_default():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    assert opt.meta_tuner is None
    assert opt.meta_tuner_info == {}


def test_meta_tuner_enabled_exposes_params():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3, use_meta_tuner=True)
    assert opt.meta_tuner is not None
    info = opt.meta_tuner_info
    for key in ["base_lr", "eta", "T_p", "lambda_r"]:
        assert key in info


def test_meta_tuner_adapts_params_over_training():
    """
    Measured fact: different DAEG states trigger different adjustments
    (UNCERT tunes T_p/eta, PRIDE/OVER tune eta only, FOOL tunes lr_scale
    -- but only once held for min_dwell_lr steps --, SURPRISE tunes
    lambda_r — see MetaAutoTuner._compute_adjustment). There is no
    guarantee any specific run hits a state that touches lr specifically
    within a fixed step budget, so the honest, mechanism-level assertion
    is: if the tuner fired at all (tune_history non-empty), at least one
    of its four tracked parameters actually deviates from the initial
    values -- not that lr changes deterministically every run.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3, use_meta_tuner=True)

    initial_params = dict(opt.meta_tuner_info)

    for _ in range(100):
        x = torch.randn(8, 16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()

    fired = len(opt.meta_tuner._tune_history) > 0
    assert fired, "MetaAutoTuner never fired an adjustment in 100 steps"

    final_params = opt.meta_tuner_info
    changed = any(
        abs(final_params[k] - initial_params[k]) > 1e-12
        for k in initial_params
    )
    assert changed, (
        f"Tuner fired {len(opt.meta_tuner._tune_history)} times but no "
        f"tracked parameter changed: {initial_params} -> {final_params}"
    )


def test_meta_tuner_no_nan_over_training():
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3, use_meta_tuner=True)

    for _ in range(40):
        x = torch.randn(8, 16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()

    for p in model.parameters():
        assert not torch.isnan(p).any()
