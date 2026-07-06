"""
Split-CIFAR-10 continual-learning benchmark — real-data validation of the
synthetic result (DAEG ~2x less catastrophic forgetting than Adam) and of
the ablation conclusion (the Continuum active-depth damping is the driver).

Protocol:
    CIFAR-10 split into 5 tasks x 2 classes ([0,1], [2,3], ... [8,9]).
    One model with a single shared 10-way head is trained on the tasks
    SEQUENTIALLY (each phase sees only that task's classes). After each
    phase we record accuracy on the just-learned task; at the end we
    re-evaluate every task.

    forgetting      = mean over tasks 1..4 of (acc_after_learning - acc_final)
    mean_final_acc  = mean over all 5 tasks of final accuracy

Variants (chosen from the ablation study in continual_ablation.py):
    adam            torch.optim.Adam baseline
    daeg_full       AdamWithDAEGModulation (all mechanisms)
    continuum_only  DAEG with state-damping and rubber disabled --
                    isolates the mechanism the ablation identified

Incremental & resumable like full_benchmark.py: one row per finished
(variant, seed) in continual_summary.csv; already-done pairs are skipped.

Colab (after the main benchmark, same session):
    !python daeg/benchmarks/split_cifar_continual.py \
        --results-dir /content/drive/MyDrive/daeg_results

Smoke test (CPU, synthetic):
    python benchmarks/split_cifar_continual.py --smoke
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset


from continual_ablation import AblatedDAEG  # noqa: E402  (shared subclass)
from daeg.fisher import FisherMemory  # noqa: E402
from daeg.resonant import ResonantDAEG  # noqa: E402

# ablation combos reusable via --variants (real-data ablation)
ABLATION = {
    "no_state":      ("state",),
    "no_rubber":     ("rubber",),
    "no_continuum":  ("continuum",),
    "only_state":    ("rubber", "continuum"),
    "only_rubber":   ("state", "continuum"),
    "continuum_only": ("state", "rubber"),
}

TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


class TinyCNN(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_variant(name: str, model: nn.Module):
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=1e-3)
    if name in ("daeg_full", "daeg_fisher"):
        return AblatedDAEG(model.parameters(), lr=1e-3)
    if name == "resonant":
        return ResonantDAEG(model.parameters(), lr=1e-3)
    if name in ABLATION:
        return AblatedDAEG(model.parameters(), lr=1e-3,
                           disable=ABLATION[name])
    raise ValueError(f"unknown variant {name!r}")


def _param_grads_numpy(model):
    return {f"p{i}": p.grad.detach().cpu().numpy()
            for i, p in enumerate(model.parameters()) if p.grad is not None}


def _fisher_task_end(fisher, model, dl, criterion, device, max_batches=20):
    """End-of-task Fisher pass: accumulate squared grads over the task,
    normalise, snapshot weights. Uses daeg.fisher exactly as designed."""
    fisher.reset_accumulation()
    model.train()
    for b, (x, y) in enumerate(dl):
        if b >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        criterion(model(x), y).backward()
        fisher.accumulate(_param_grads_numpy(model))
    model.zero_grad()
    fisher.finalise()
    fisher.snapshot_weights({f"p{i}": p.detach().cpu().numpy()
                             for i, p in enumerate(model.parameters())})


def load_split_cifar(data_dir: str, smoke: bool):
    """Returns (train_subsets, test_subsets) — one per task."""
    if smoke:
        g = torch.Generator().manual_seed(0)
        def synth(n):
            x = torch.randn(n, 3, 32, 32, generator=g)
            y = torch.randint(0, 10, (n,), generator=g)
            # plant a learnable signal: shift channel 0 by the class index
            x[:, 0] += y.float().view(-1, 1, 1) * 0.5
            return TensorDataset(x, y)
        full_train, full_test = synth(2000), synth(1000)
        train_targets = full_train.tensors[1]
        test_targets = full_test.tensors[1]
    else:
        import torchvision
        import torchvision.transforms as T
        tf = T.Compose([T.ToTensor(),
                        T.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))])
        full_train = torchvision.datasets.CIFAR10(
            data_dir, train=True, download=True, transform=tf)
        full_test = torchvision.datasets.CIFAR10(
            data_dir, train=False, download=True, transform=tf)
        train_targets = torch.tensor(full_train.targets)
        test_targets = torch.tensor(full_test.targets)

    train_subsets, test_subsets = [], []
    for a, b in TASKS:
        tr_idx = ((train_targets == a) | (train_targets == b)).nonzero().flatten()
        te_idx = ((test_targets == a) | (test_targets == b)).nonzero().flatten()
        train_subsets.append(Subset(full_train, tr_idx.tolist()))
        test_subsets.append(Subset(full_test, te_idx.tolist()))
    return train_subsets, test_subsets


def _accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += int((model(x).argmax(1) == y).sum())
            total += len(y)
    return correct / total


def run_one(variant, seed, epochs_per_task, batch, data_dir, device, smoke):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_subsets, test_subsets = load_split_cifar(data_dir, smoke)
    model = TinyCNN().to(device)
    opt = make_variant(variant, model)
    criterion = nn.CrossEntropyLoss()
    test_loaders = [DataLoader(s, batch_size=512) for s in test_subsets]

    fisher = FisherMemory() if variant == "daeg_fisher" else None

    acc_after = []
    for t_idx, train_set in enumerate(train_subsets):
        dl = DataLoader(train_set, batch_size=batch, shuffle=True,
                        num_workers=2, drop_last=True)
        model.train()
        for _ in range(epochs_per_task):
            for x, y in dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                if fisher is not None and fisher.has_snapshot:
                    # elastic pull toward previous-task weights, gradient-space
                    for i, p in enumerate(model.parameters()):
                        if p.grad is None:
                            continue
                        pen = fisher.get_penalty(
                            f"p{i}", p.detach().cpu().numpy())
                        p.grad.add_(torch.from_numpy(pen).to(p.grad))
                if isinstance(opt, ResonantDAEG):
                    opt.step(x_current=x)
                else:
                    opt.step()
        if fisher is not None:
            _fisher_task_end(fisher, model, dl, criterion, device)
        acc = _accuracy(model, test_loaders[t_idx], device)
        acc_after.append(acc)
        print(f"  {variant}/s{seed} task {t_idx + 1}/{len(TASKS)} "
              f"learned: acc={acc:.4f}", flush=True)

    acc_final = [_accuracy(model, dl, device) for dl in test_loaders]
    drops = [a - f for a, f in zip(acc_after[:-1], acc_final[:-1])]
    return {
        "acc_after": acc_after,
        "acc_final": acc_final,
        "forgetting": float(np.mean(drops)),
        "mean_final_acc": float(np.mean(acc_final)),
    }


def _append(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def _already_done(results_dir, variant, seed) -> bool:
    path = os.path.join(results_dir, "continual_summary.csv")
    if not os.path.exists(path):
        return False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["variant"] == variant and int(r["seed"]) == seed:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+",
                    default=["adam", "daeg_full", "continuum_only"])
    ap.add_argument("--seeds", nargs="+", type=int,
                    default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs-per-task", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.seeds = args.seeds[:1]
        args.epochs_per_task = 2
        args.batch = min(args.batch, 32)  # task subsets are tiny in smoke

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  results={os.path.abspath(args.results_dir)}",
          flush=True)

    detail_csv = os.path.join(args.results_dir, "continual_tasks.csv")
    summary_csv = os.path.join(args.results_dir, "continual_summary.csv")

    for variant in args.variants:
        for seed in args.seeds:
            if _already_done(args.results_dir, variant, seed):
                print(f"skip (done): {variant}/s{seed}", flush=True)
                continue
            print(f"run: {variant}/s{seed}", flush=True)
            t0 = time.time()
            r = run_one(variant, seed, args.epochs_per_task, args.batch,
                        args.data_dir, device, args.smoke)
            for i in range(len(TASKS)):
                _append(detail_csv,
                        ["variant", "seed", "task", "acc_after", "acc_final"],
                        [variant, seed, i,
                         f"{r['acc_after'][i]:.5f}", f"{r['acc_final'][i]:.5f}"])
            _append(summary_csv,
                    ["variant", "seed", "forgetting", "mean_final_acc",
                     "total_sec"],
                    [variant, seed, f"{r['forgetting']:.5f}",
                     f"{r['mean_final_acc']:.5f}", f"{time.time() - t0:.0f}"])
            print(f"  -> forgetting={r['forgetting']:+.4f} "
                  f"mean_final_acc={r['mean_final_acc']:.4f}", flush=True)

    # Aggregate table if everything requested is present
    print("\n=== summary (mean +/- std over seeds) ===", flush=True)
    if os.path.exists(summary_csv):
        rows = list(csv.DictReader(open(summary_csv, newline="")))
        for variant in args.variants:
            f = [float(r["forgetting"]) for r in rows if r["variant"] == variant]
            a = [float(r["mean_final_acc"]) for r in rows if r["variant"] == variant]
            if f:
                print(f"{variant:16s} forgetting {np.mean(f):+.4f} "
                      f"+/- {np.std(f):.4f}   final_acc {np.mean(a):.4f} "
                      f"+/- {np.std(a):.4f}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
