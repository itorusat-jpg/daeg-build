import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
import torch.nn as nn
from daeg.meta_tuner import MetaAutoTuner, PHI
from daeg.hybrid import AdamWithDAEGModulation


def test_pride_never_changes_lr_even_with_sustained_dwell():
    """PRIDE used to scale base_lr on every noisy transition into the state.
    Now it must only ever move eta -- never lr, no matter how long PRIDE
    is held."""
    tuner = MetaAutoTuner(init_lr=1e-3, init_eta=0.5)
    initial_lr = tuner.base_lr

    fired = False
    for _ in range(30):
        adj = tuner.step('PRIDE', grad_norm=1.0, loss=1.0)
        if adj is not None:
            fired = True
            assert tuner.base_lr == initial_lr, "PRIDE must never change base_lr"

    assert fired, "PRIDE should have fired at least once in 30 steps"
    assert tuner.eta < 0.5, "PRIDE should still brake eta"


def test_over_never_changes_lr_even_with_sustained_dwell():
    """Same guarantee as PRIDE: OVER brakes eta only, never lr."""
    tuner = MetaAutoTuner(init_lr=1e-3, init_eta=0.5)
    initial_lr = tuner.base_lr

    fired = False
    for _ in range(30):
        adj = tuner.step('OVER', grad_norm=1.0, loss=1.0)
        if adj is not None:
            fired = True
            assert tuner.base_lr == initial_lr, "OVER must never change base_lr"

    assert fired, "OVER should have fired at least once in 30 steps"
    assert tuner.eta < 0.5, "OVER should still brake eta"


def test_fool_does_not_change_lr_before_min_dwell_lr():
    """A short-lived/noisy FOOL state (dwell < min_dwell_lr) must not move
    base_lr. Only genuinely sustained stagnation (dwell >= min_dwell_lr)
    earns the escape jump."""
    tuner = MetaAutoTuner(init_lr=1e-3, init_eta=0.5, min_dwell=3, min_dwell_lr=8)
    initial_lr = tuner.base_lr

    # Steps 1..7 in FOOL: generic min_dwell(3) gate passes from step 3
    # onward, but _compute_adjustment must keep refusing until dwell hits 8.
    for _ in range(7):
        tuner.step('FOOL', grad_norm=1.0, loss=1.0)
        assert tuner.base_lr == initial_lr, "FOOL fired lr change too early"

    # Step 8: dwell finally reaches min_dwell_lr -- lr escape should fire.
    adj = tuner.step('FOOL', grad_norm=1.0, loss=1.0)
    assert adj is not None and 'base_lr' in adj
    assert tuner.base_lr == initial_lr * PHI


def test_fool_lr_jump_resets_after_firing():
    """After the lr escape fires, dwell/cooldown reset -- a second escape
    requires another full min_dwell_lr stretch, not an immediate re-fire."""
    tuner = MetaAutoTuner(init_lr=1e-3, init_eta=0.5, min_dwell=3, min_dwell_lr=8)

    for _ in range(8):
        tuner.step('FOOL', grad_norm=1.0, loss=1.0)
    lr_after_first_fire = tuner.base_lr
    assert lr_after_first_fire == 1e-3 * PHI

    # Immediately after firing: cooldown blocks any adjustment for a few
    # steps regardless of state.
    adj = tuner.step('FOOL', grad_norm=1.0, loss=1.0)
    assert adj is None
    assert tuner.base_lr == lr_after_first_fire


def test_synthetic_training_no_wild_loss_oscillation():
    """End-to-end sanity check on a simple synthetic regression problem:
    with the fixed tuner, loss should not swing wildly (up more than 3x
    between consecutive logged steps) once past an initial warmup window.
    This is the failure mode observed on the CIFAR-10 Kaggle run with the
    unfixed tuner (use_meta_tuner=True, PRIDE/OVER scaling lr on noise)."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3, use_meta_tuner=True)

    losses = []
    for _ in range(100):
        x = torch.randn(8, 16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()
        losses.append(float(loss))

    warmup = 20
    max_ratio = max(
        losses[t + 1] / losses[t]
        for t in range(warmup, len(losses) - 1)
        if losses[t] > 1e-9
    )
    assert max_ratio <= 3.0, (
        f"Loss spiked {max_ratio:.2f}x between consecutive steps after "
        f"warmup -- tuner may still be destabilizing training: {losses[warmup:]}"
    )
