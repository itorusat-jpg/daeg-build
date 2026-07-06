"""Unit tests for the Fisher anti-forgetting mechanism — first coverage
of daeg/fisher.py (the mechanism had zero tests and zero benchmark usage
before the verification-matrix pass of 2026-07)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np

from daeg.fisher import FisherMemory, ConsolidationState, PHI, PHI_INV


def _fit_task(fisher, key, grads):
    for g in grads:
        fisher.accumulate({key: g})
    fisher.finalise()


def test_accumulate_and_finalise_normalises_to_unit_max():
    f = FisherMemory()
    _fit_task(f, "w1", [np.array([1.0, 2.0]), np.array([2.0, 1.0])])
    f.accumulate({"w2": np.array([0.1, 0.1])})
    f.finalise()
    assert max(f.fisher_norm.values()) <= 1.0 + 1e-9
    # the strong-gradient param must be the most protected one
    assert f.fisher_norm["w1"] > f.fisher_norm["w2"]


def test_lambda_range_is_base_to_phi_squared():
    f = FisherMemory(lambda_r_base=1.0)
    # before any snapshot: unprotected -> base
    assert f.get_lambda("w") == 1.0

    _fit_task(f, "w", [np.array([3.0])])
    f.snapshot_weights({"w": np.array([1.0])})
    # single param normalises to F=1 -> lambda = base*(1+phi) = base*phi^2
    assert np.isclose(f.get_lambda("w"), 1.0 + PHI)
    assert np.isclose(1.0 + PHI, PHI ** 2, atol=1e-9)  # golden identity
    # unknown param stays at base
    assert f.get_lambda("unknown") == 1.0


def test_penalty_pulls_toward_snapshot():
    f = FisherMemory()
    _fit_task(f, "w", [np.array([1.0, 1.0])])
    theta_A = np.array([1.0, -1.0])
    f.snapshot_weights({"w": theta_A})

    theta_now = np.array([2.0, -3.0])
    pen = f.get_penalty("w", theta_now)
    # penalty = phi_inv * F * (theta - theta_A); F=1 here
    assert np.allclose(pen, PHI_INV * (theta_now - theta_A))
    # subtracting the penalty from the update direction moves theta toward
    # theta_A: gradient-space elastic pull, sign must match (theta - theta_A)
    assert np.all(np.sign(pen) == np.sign(theta_now - theta_A))


def test_penalty_zero_without_snapshot_or_unknown_param():
    f = FisherMemory()
    z = f.get_penalty("w", np.array([5.0]))
    assert np.allclose(z, 0.0)
    _fit_task(f, "w", [np.array([1.0])])
    f.snapshot_weights({"w": np.array([0.0])})
    assert np.allclose(f.get_penalty("other", np.array([5.0])), 0.0)


def test_reset_accumulation_keeps_fisher_and_snapshot():
    f = FisherMemory()
    _fit_task(f, "w", [np.array([1.0])])
    f.snapshot_weights({"w": np.array([7.0])})
    f.reset_accumulation()
    assert f._n_accum == 0 and not f._accum
    assert f.has_snapshot and "w" in f.fisher_norm


def test_protection_summary_shape():
    f = FisherMemory(lambda_r_base=0.5)
    assert f.get_protection_summary() == {}
    _fit_task(f, "w", [np.array([1.0])])
    s = f.get_protection_summary()
    assert s["n_params"] == 1
    assert np.isclose(s["lambda_r_range"][1], 0.5 * PHI ** 2)


def test_consolidation_triggers_on_sustained_boundary_and_expires():
    c = ConsolidationState(tau_m=20.0)   # n_consolidate = floor(20*phi_inv)=12
    assert not c.is_active
    # one boundary signal is not enough (needs 2 consecutive)
    assert c.update(grad_norm=1.0, state_changed=True) is False
    triggered = c.update(grad_norm=1.0, state_changed=True)
    assert triggered and c.is_active
    assert c.steps_remaining == c.n_consolidate

    # phase must expire after n_consolidate quiet steps
    for _ in range(c.n_consolidate):
        c.update(grad_norm=0.0, state_changed=False)
    assert not c.is_active


def test_consolidation_ignores_isolated_noise():
    c = ConsolidationState(tau_m=100.0)
    fired = False
    # alternating signal/quiet never reaches 2 consecutive signals
    for i in range(30):
        fired |= c.update(grad_norm=1.0, state_changed=(i % 2 == 0))
    assert not fired and not c.is_active


def test_two_task_toy_retention_with_fisher_pull():
    """Integration: linear weight trained to task A target, then task B.
    With the Fisher elastic pull applied to the gradient, the weight must
    end closer to task A's optimum than without it (less forgetting)."""
    rng = np.random.default_rng(0)

    def run(with_fisher: bool) -> float:
        w = np.zeros(4)
        target_A = np.array([1.0, -1.0, 0.5, 2.0])
        target_B = np.array([-2.0, 3.0, -1.0, 0.0])
        fisher = FisherMemory()
        # task A: plain SGD toward target_A, accumulate fisher at the end
        for _ in range(200):
            g = 2 * (w - target_A) + rng.normal(0, 0.05, 4)
            w -= 0.05 * g
            fisher.accumulate({"w": g})
        fisher.finalise()
        fisher.snapshot_weights({"w": w})
        # task B: SGD toward target_B, optionally with consolidation pull
        for _ in range(200):
            g = 2 * (w - target_B) + rng.normal(0, 0.05, 4)
            if with_fisher:
                g = g + fisher.get_penalty("w", w)
            w -= 0.05 * g
        return float(np.linalg.norm(w - target_A))

    drift_plain = run(with_fisher=False)
    drift_fisher = run(with_fisher=True)
    assert drift_fisher < drift_plain, (
        f"Fisher pull did not reduce forgetting: "
        f"{drift_fisher:.3f} vs {drift_plain:.3f}")


def test_core_consolidation_penalty_respects_param_key():
    """Regression: get_consolidation_penalty used to ignore its param_key
    argument and key by id(weight_tensor) — since callers pass p.data
    (a different object than the id used during accumulation), the Fisher
    lookup silently missed and the penalty was always zero."""
    import copy
    import torch
    from daeg.core import DAEGOptimizer
    from daeg.configs import CONFIG_DEFAULT

    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 10
    daeg = DAEGOptimizer(cfg)

    key = "w0"
    daeg.accumulate_fisher({key: np.array([1.0, 1.0])})
    daeg.finalise_task({key: np.array([0.0, 0.0])})
    # force consolidation active so the penalty path is exercised
    daeg.consolidation._active = True
    daeg.consolidation._steps_remaining = 5

    w = torch.tensor([2.0, -2.0])
    pen = daeg.get_consolidation_penalty(key, w)
    assert pen is not None
    assert torch.all(pen.abs() > 0), (
        "penalty is zero — param_key lookup broken again")
