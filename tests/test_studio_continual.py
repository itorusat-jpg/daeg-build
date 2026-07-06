import torch

from daeg.studio.continual import run_benchmark, compare


def _adam(p):
    return torch.optim.Adam(p, lr=1e-3)


def test_benchmark_structure_and_learning():
    res = run_benchmark(_adam, n_tasks=2, steps_per_task=150,
                        seed=0, tier="enterprise")
    assert len(res["acc_after_learning"]) == 2
    assert len(res["acc_final"]) == 2
    # model must actually learn each task well above 4-class chance (0.25)
    assert all(a > 0.5 for a in res["acc_after_learning"]), res
    assert 0.0 <= res["mean_final_acc"] <= 1.0


def test_forgetting_is_measured():
    res = run_benchmark(_adam, n_tasks=3, steps_per_task=150,
                        seed=1, tier="enterprise")
    # forgetting = drop on earlier tasks; can be small but must be finite
    assert isinstance(res["forgetting"], float)
    assert -1.0 <= res["forgetting"] <= 1.0


def test_deterministic_given_seed():
    a = run_benchmark(_adam, n_tasks=2, steps_per_task=60, seed=7,
                      tier="enterprise")
    b = run_benchmark(_adam, n_tasks=2, steps_per_task=60, seed=7,
                      tier="enterprise")
    assert a == b


def test_compare_includes_daeg_when_available():
    res = compare(n_tasks=2, steps_per_task=60, seed=0, tier="enterprise")
    assert "Adam" in res
    # sibling daeg repo is on sys.path via conftest -> DAEG must be present
    assert "DAEG_HYBRID" in res
    for r in res.values():
        assert isinstance(r, dict) and "forgetting" in r
