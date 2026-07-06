"""
Multi-seed continual-learning comparison: Adam vs DAEG_HYBRID.

Runs the enterprise continual suite over several seeds and reports
mean +/- std for forgetting and final accuracy. CPU-only, minutes.

    python benchmarks/continual_multiseed.py
"""
import os
import sys


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from daeg.studio import compare

SEEDS = [0, 1, 2, 3, 4]


def main():
    agg: dict[str, dict[str, list[float]]] = {}
    for seed in SEEDS:
        results = compare(n_tasks=3, steps_per_task=200, seed=seed,
                          tier="enterprise")
        for name, r in results.items():
            if not isinstance(r, dict):
                continue
            agg.setdefault(name, {"forgetting": [], "mean_final_acc": []})
            agg[name]["forgetting"].append(r["forgetting"])
            agg[name]["mean_final_acc"].append(r["mean_final_acc"])
        print(f"seed {seed}: " + "  ".join(
            f"{n}: forg={r['forgetting']:+.3f} acc={r['mean_final_acc']:.3f}"
            for n, r in results.items() if isinstance(r, dict)))

    print(f"\n=== {len(SEEDS)} seeds, 3 tasks x 200 steps ===")
    for name, m in agg.items():
        f, a = np.array(m["forgetting"]), np.array(m["mean_final_acc"])
        print(f"{name:12s} forgetting {f.mean():+.4f} +/- {f.std():.4f}   "
              f"final_acc {a.mean():.4f} +/- {a.std():.4f}")


if __name__ == "__main__":
    main()
