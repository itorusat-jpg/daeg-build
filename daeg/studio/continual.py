import numpy as np
import torch
import torch.nn as nn
from daeg.studio.tiers import resolve_tier, require
_IN, _CLASSES, _HIDDEN = (32, 4, 64)

def _make_task(seed: int):
    g = torch.Generator().manual_seed(seed)
    teacher = torch.randn(_IN, _CLASSES, generator=g)

    def sample(n: int, sample_seed: int):
        gs = torch.Generator().manual_seed(sample_seed)
        x = torch.randn(n, _IN, generator=gs)
        y = (x @ teacher + 0.1 * torch.randn(n, _CLASSES, generator=gs)).argmax(dim=1)
        return (x, y)
    return sample

def _accuracy(model, x, y) -> float:
    with torch.no_grad():
        return float((model(x).argmax(dim=1) == y).float().mean())

def run_benchmark(optimizer_factory, n_tasks: int=3, steps_per_task: int=200, batch: int=64, seed: int=0, tier: str | None=None) -> dict:
    current = resolve_tier(tier)
    require('Continual-learning benchmark', 'enterprise', current)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(_IN, _HIDDEN), nn.ReLU(), nn.Linear(_HIDDEN, _CLASSES))
    opt = optimizer_factory(model.parameters())
    criterion = nn.CrossEntropyLoss()
    tasks = [_make_task(seed * 1000 + t) for t in range(n_tasks)]
    evals = [t(512, sample_seed=seed * 1000 + i + 500) for i, t in enumerate(tasks)]
    acc_after = []
    for t_idx, task in enumerate(tasks):
        for s in range(steps_per_task):
            x, y = task(batch, sample_seed=seed * 100000 + t_idx * 1000 + s)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        acc_after.append(_accuracy(model, *evals[t_idx]))
    acc_final = [_accuracy(model, *ev) for ev in evals]
    drops = [a - f for a, f in zip(acc_after[:-1], acc_final[:-1])]
    return {'acc_after_learning': acc_after, 'acc_final': acc_final, 'forgetting': float(np.mean(drops)) if drops else 0.0, 'mean_final_acc': float(np.mean(acc_final))}

def compare(factories: dict | None=None, tier: str | None=None, **kwargs) -> dict:
    current = resolve_tier(tier)
    require('Continual-learning benchmark', 'enterprise', current)
    if factories is None:
        factories = {'Adam': lambda p: torch.optim.Adam(p, lr=0.001)}
        try:
            from daeg import AdamWithDAEGModulation
            factories['DAEG_HYBRID'] = lambda p: AdamWithDAEGModulation(p, lr=0.001)
        except ImportError:
            factories['_note'] = None
    results = {}
    for name, factory in factories.items():
        if factory is None:
            results[name] = 'daeg package not importable; DAEG comparison skipped'
            continue
        results[name] = run_benchmark(factory, tier=current, **kwargs)
    return results