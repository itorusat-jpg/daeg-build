"""
tests/test_integration.py — интеграционный тест: ResonantDAEG vs Adam на 20 шагах
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn

from daeg.resonant import ResonantDAEG


def train_loop(optimizer, model, steps=20, seed=42):
    torch.manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for _ in range(steps):
        x = torch.randn(16, 32)
        y = torch.randint(0, 8, (16,))
        optimizer.zero_grad()
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        if isinstance(optimizer, ResonantDAEG):
            optimizer.step(x_current=x)
        else:
            optimizer.step()
        losses.append(float(loss.item()))
    return losses


def make_model(seed=42):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(32, 64), nn.ReLU(),
        nn.Linear(64, 8),
    )


def test_resonant_loss_decreases():
    torch.manual_seed(7)
    model = make_model(seed=7)
    opt   = ResonantDAEG(model.parameters(), lr=3e-3)
    losses = train_loop(opt, model, steps=50, seed=7)
    avg_first  = sum(losses[:5])  / 5
    avg_last   = sum(losses[-5:]) / 5
    assert avg_last < avg_first, (
        f"Loss должен снижаться: avg_first={avg_first:.4f} avg_last={avg_last:.4f}"
    )


def test_resonant_vs_adam_comparable():
    """ResonantDAEG и Adam должны давать сравнимые потери (±50%)."""
    model_r = make_model(seed=0)
    model_a = make_model(seed=0)

    opt_r = ResonantDAEG(model_r.parameters(), lr=1e-3)
    opt_a = torch.optim.Adam(model_a.parameters(), lr=1e-3)

    losses_r = train_loop(opt_r, model_r)
    losses_a = train_loop(opt_a, model_a)

    final_r = losses_r[-1]
    final_a = losses_a[-1]

    ratio = final_r / (final_a + 1e-8)
    assert 0.5 < ratio < 2.0, (
        f"ResonantDAEG loss={final_r:.4f}, Adam loss={final_a:.4f}, ratio={ratio:.2f}"
    )


def test_resonant_familiar_vs_novel():
    """
    При знакомом входе (k≈1) веса обновляются сильнее,
    при новом входе (k→0) — слабее.
    """
    model = make_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-2, sigma=0.5)
    criterion = nn.CrossEntropyLoss()

    # Прогрев на фиксированном x
    x_fixed = torch.zeros(8, 32)
    for _ in range(5):
        opt.zero_grad()
        criterion(model(x_fixed), torch.randint(0, 8, (8,))).backward()
        opt.step(x_current=x_fixed)

    k_familiar = opt.kernel_value

    # Один шаг с далёким x
    x_novel = torch.ones(8, 32) * 10.0
    opt.zero_grad()
    criterion(model(x_novel), torch.randint(0, 8, (8,))).backward()
    opt.step(x_current=x_novel)
    k_novel = opt.kernel_value

    assert k_novel < k_familiar, (
        f"k_novel={k_novel:.4f} должен быть < k_familiar={k_familiar:.4f}"
    )


def test_no_nan_in_params():
    model = make_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-3)
    losses = train_loop(opt, model, steps=30)
    for p in model.parameters():
        assert not torch.isnan(p).any(), "NaN в параметрах модели"
    assert not any(torch.isnan(torch.tensor(l)) for l in losses), "NaN в потерях"


def test_resonant_meta_tuner_disabled_by_default():
    model = make_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-3)
    assert opt.meta_tuner is None


def test_resonant_meta_tuner_enabled_creates_tuner_and_trains():
    model = make_model(seed=3)
    opt   = ResonantDAEG(model.parameters(), lr=1e-3, use_meta_tuner=True)
    assert opt.meta_tuner is not None

    losses = train_loop(opt, model, steps=30, seed=3)

    for p in model.parameters():
        assert not torch.isnan(p).any(), "NaN в параметрах модели"
    assert not any(torch.isnan(torch.tensor(l)) for l in losses), "NaN в потерях"
