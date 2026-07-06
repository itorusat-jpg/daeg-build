"""
DAEG full benchmark — canonical, git-versioned replacement for the old
Kaggle-notebook script (which lived only inside the notebook and was lost).

Datasets:   CIFAR-10, CIFAR-100 (torchvision), covtype tabular (sklearn)
Optimizers: adam, adamw, daeg_hybrid (use_meta_tuner=False), daeg_pure
Seeds:      42, 123, 456 (default)

Incremental & resumable: per-epoch rows stream into epochs.csv, one line
per finished run goes to finals.csv. A (dataset, optimizer, seed) triple
already present in finals.csv is skipped, so an interrupted session
continues where it stopped — point --results-dir at persistent storage
(Google Drive on Colab).

Colab quickstart (3 cells):
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    tok = userdata.get('GH_TOKEN')
    !pip -q install git+https://{tok}@github.com/itorusat-jpg/daeg.git@v2.1.1
    !git clone https://{tok}@github.com/itorusat-jpg/daeg-studio.git
    !python daeg-studio/benchmarks/full_benchmark.py \
        --results-dir /content/drive/MyDrive/daeg_results

Smoke test (CPU, ~1 min, synthetic data):
    python benchmarks/full_benchmark.py --smoke
"""
import argparse
import copy
import csv
import os
import sys
import time

# make the repo root importable when running from a checkout
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Models ────────────────────────────────────────────────────────────────────


class SmallCNN(nn.Module):
    """3-block ConvNet for CIFAR-scale images."""

    def __init__(self, n_classes: int):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1),
                nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(block(3, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 4 * 4, 512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class TabularMLP(nn.Module):
    def __init__(self, n_in: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# ── Datasets ──────────────────────────────────────────────────────────────────


def load_dataset(name: str, data_dir: str, smoke: bool):
    if smoke:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(512, 3, 32, 32, generator=g)
        y = torch.randint(0, 10, (512,), generator=g)
        xt = torch.randn(128, 3, 32, 32, generator=g)
        yt = torch.randint(0, 10, (128,), generator=g)
        return (TensorDataset(x, y), TensorDataset(xt, yt),
                lambda: SmallCNN(10))

    if name in ("cifar10", "cifar100"):
        import torchvision
        import torchvision.transforms as T
        norm = T.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
        train_tf = T.Compose([T.RandomCrop(32, padding=4),
                              T.RandomHorizontalFlip(), T.ToTensor(), norm])
        test_tf = T.Compose([T.ToTensor(), norm])
        cls = (torchvision.datasets.CIFAR10 if name == "cifar10"
               else torchvision.datasets.CIFAR100)
        n = 10 if name == "cifar10" else 100
        train = cls(data_dir, train=True, download=True, transform=train_tf)
        test = cls(data_dir, train=False, download=True, transform=test_tf)
        return train, test, lambda: SmallCNN(n)

    if name == "covtype":
        from sklearn.datasets import fetch_covtype
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        d = fetch_covtype(data_home=data_dir)
        x_tr, x_te, y_tr, y_te = train_test_split(
            d.data, d.target - 1, test_size=0.2, random_state=0,
            stratify=d.target)
        sc = StandardScaler().fit(x_tr)
        to_t = lambda a: torch.tensor(a, dtype=torch.float32)
        train = TensorDataset(to_t(sc.transform(x_tr)),
                              torch.tensor(y_tr, dtype=torch.long))
        test = TensorDataset(to_t(sc.transform(x_te)),
                             torch.tensor(y_te, dtype=torch.long))
        return train, test, lambda: TabularMLP(d.data.shape[1], 7)

    raise ValueError(f"unknown dataset {name!r}")


# ── Optimizers ────────────────────────────────────────────────────────────────


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al., 2023, "Symbolic Discovery of Optimization
    Algorithms") — sign-of-interpolated-momentum update. Inline
    implementation of the published pseudocode to avoid an extra
    dependency. Hyperparameters follow the paper's guidance: lr ~3-10x
    smaller than Adam's, weight decay ~3-10x larger."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-2):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                update = (m * b1 + p.grad * (1 - b1)).sign_()
                if wd != 0:
                    update = update.add(p, alpha=wd)
                p.add_(update, alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss


def make_optimizer(name: str, model: nn.Module, total_steps: int):
    """Returns (torch_optimizer, daeg_pure_modulator_or_None)."""
    params = model.parameters()
    if name == "adam":
        return torch.optim.Adam(params, lr=1e-3), None
    if name == "adamw":
        return torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2), None
    if name == "lion":
        return Lion(params, lr=1e-4, weight_decay=1e-2), None
    if name == "daeg_hybrid":
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(params, lr=1e-3,
                                      use_meta_tuner=False), None
    if name == "daeg_hybrid_tuner":
        # meta-tuner ON: its designed scenario is noisy data — benchmark it
        # there (--label-noise), not as a default
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(params, lr=1e-3,
                                      use_meta_tuner=True), None
    if name == "daeg_pure":
        from daeg import DAEGOptimizer, CONFIG_DEFAULT
        cfg = copy.deepcopy(CONFIG_DEFAULT)
        cfg["training"]["total_steps"] = total_steps
        modulator = DAEGOptimizer(cfg)
        sgd = torch.optim.SGD(params, lr=cfg["model_params"]["base_lr"],
                              momentum=cfg["model_params"]["mu"])
        return sgd, modulator
    raise ValueError(f"unknown optimizer {name!r}")


# ── Training ──────────────────────────────────────────────────────────────────


def corrupt_labels(train, fraction: float, n_classes: int, seed: int):
    """Flip `fraction` of train labels to a random OTHER class.
    Deterministic per seed. Supports torchvision datasets (.targets list)
    and TensorDataset (tensors[-1] = labels)."""
    if fraction <= 0:
        return train
    rng = np.random.default_rng(10_000 + seed)
    if hasattr(train, "targets"):
        y = np.asarray(train.targets)
        idx = rng.choice(len(y), size=int(fraction * len(y)), replace=False)
        shift = rng.integers(1, n_classes, size=len(idx))
        y[idx] = (y[idx] + shift) % n_classes
        train.targets = y.tolist()
        return train
    if isinstance(train, TensorDataset):
        xs, y = train.tensors[0], train.tensors[-1].clone()
        idx = rng.choice(len(y), size=int(fraction * len(y)), replace=False)
        shift = torch.from_numpy(
            rng.integers(1, n_classes, size=len(idx))).to(y.dtype)
        y[idx] = (y[idx] + shift) % n_classes
        return TensorDataset(xs, y)
    raise TypeError(f"cannot corrupt labels of {type(train)!r}")


def _n_classes(dataset: str, smoke: bool) -> int:
    if smoke:
        return 10
    return {"cifar10": 10, "cifar100": 100, "covtype": 7}[dataset]


def run_one(dataset, optimizer_name, seed, epochs, batch, data_dir,
            results_dir, device, smoke, label_noise=0.0, dataset_tag=None):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train, test, model_fn = load_dataset(dataset, data_dir, smoke)
    if label_noise > 0:
        train = corrupt_labels(train, label_noise,
                               _n_classes(dataset, smoke), seed)
    dataset_tag = dataset_tag or dataset
    model = model_fn().to(device)
    train_dl = DataLoader(train, batch_size=batch, shuffle=True,
                          num_workers=2, drop_last=True)
    test_dl = DataLoader(test, batch_size=512, num_workers=2)
    total_steps = epochs * len(train_dl)
    opt, pure = make_optimizer(optimizer_name, model, total_steps)
    criterion = nn.CrossEntropyLoss()

    epochs_csv = os.path.join(results_dir, "epochs.csv")
    step = 0
    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        losses = []
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            step += 1
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if pure is not None:
                probs = torch.softmax(logits.detach(), dim=1).mean(0)
                rhythm = step / total_steps
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad = pure.modulate_gradient(
                            p.grad, probs, float(loss), rhythm, id(p))
            opt.step()
            losses.append(float(loss))

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(device), y.to(device)
                correct += int((model(x).argmax(1) == y).sum())
                total += len(y)
        acc = correct / total
        best_acc = max(best_acc, acc)
        _append(epochs_csv,
                ["dataset", "optimizer", "seed", "epoch", "train_loss",
                 "test_acc", "sec"],
                [dataset_tag, optimizer_name, seed, epoch,
                 f"{np.mean(losses):.5f}", f"{acc:.5f}",
                 f"{time.time() - t0:.1f}"])
        print(f"  {dataset_tag}/{optimizer_name}/s{seed} "
              f"epoch {epoch}/{epochs}: loss={np.mean(losses):.4f} "
              f"acc={acc:.4f}", flush=True)

    return {"final_acc": acc, "best_acc": best_acc}


# ── Incremental CSV / skip logic ──────────────────────────────────────────────


def _append(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def _already_done(results_dir, dataset, optimizer, seed) -> bool:
    path = os.path.join(results_dir, "finals.csv")
    if not os.path.exists(path):
        return False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["dataset"] == dataset and r["optimizer"] == optimizer
                    and int(r["seed"]) == seed):
                return True
    return False


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cifar10", "cifar100", "covtype"])
    ap.add_argument("--optimizers", nargs="+",
                    default=["adam", "adamw", "daeg_hybrid", "daeg_pure"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--label-noise", type=float, default=0.0,
                    help="fraction of train labels to corrupt (e.g. 0.2); "
                         "rows are tagged <dataset>_ln<pct> so clean and "
                         "noisy results coexist in the same CSVs")
    ap.add_argument("--smoke", action="store_true",
                    help="synthetic data, 2 epochs, CPU-friendly plumbing test")
    args = ap.parse_args()

    if args.smoke:
        args.datasets, args.epochs = ["smoke"], 2
        args.seeds = args.seeds[:2]

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  results={os.path.abspath(args.results_dir)}",
          flush=True)

    for dataset in args.datasets:
        tag = (f"{dataset}_ln{int(args.label_noise * 100)}"
               if args.label_noise > 0 else dataset)
        for opt_name in args.optimizers:
            for seed in args.seeds:
                if _already_done(args.results_dir, tag, opt_name, seed):
                    print(f"skip (done): {tag}/{opt_name}/s{seed}",
                          flush=True)
                    continue
                print(f"run: {tag}/{opt_name}/s{seed}", flush=True)
                t0 = time.time()
                res = run_one(dataset, opt_name, seed, args.epochs,
                              args.batch, args.data_dir, args.results_dir,
                              device, args.smoke,
                              label_noise=args.label_noise, dataset_tag=tag)
                _append(os.path.join(args.results_dir, "finals.csv"),
                        ["dataset", "optimizer", "seed", "final_acc",
                         "best_acc", "total_sec"],
                        [tag, opt_name, seed,
                         f"{res['final_acc']:.5f}", f"{res['best_acc']:.5f}",
                         f"{time.time() - t0:.0f}"])
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
