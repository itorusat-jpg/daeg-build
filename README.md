# DAEG — Adaptive Gradient Modulation for PyTorch

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary. See LICENSE.

One self-contained repository: the optimizer family (`daeg/`), the
training telemetry suite (`daeg/studio/`), every benchmark that produced
the numbers below (`benchmarks/`), and 94 tests (`tests/`).

## Install & quickstart

```bash
pip install -e .
```

```python
from daeg import AdamWithDAEGModulation   # drop-in Adam replacement

optimizer = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
# ...standard training loop, nothing else changes
```

## Measured results (full record: docs/RESULTS.md)

Colab T4, 3 seeds, vs Adam / AdamW / Lion:

| final acc | CIFAR-10 | CIFAR-100 | covtype |
|---|---|---|---|
| best baseline | 0.9052 (Lion) | 0.6575 (Lion) | **0.9330 (Adam)** |
| DAEG_HYBRID | 0.9044 | 0.6608 | 0.9314 |
| DAEG_PURE | **0.9063** | **0.6796** | 0.9282 |

- Advantage **grows with task difficulty** (+3.6pp over Adam on
  CIFAR-100, every seed above every baseline seed); parity on easy tasks.
- Sequential-task retention (split-CIFAR): **+53%** knowledge retained
  vs Adam, consistent across all seeds.
- Transformer fine-tune (DistilBERT): parity at normal budgets with
  **5× lower** run-to-run variance.
- Seed-to-seed variance is the smallest in the field in almost every
  benchmark — predictability is a core property, not a side effect.

## Modes table — what to enable and why

Every mode below is unit-tested AND benchmark-judged (no unverified
features policy). Evidence: docs/RESULTS.md.

| Mode | How | When to use | Verdict |
|---|---|---|---|
| **HYBRID** (default) | `AdamWithDAEGModulation(params, lr)` | everywhere you use Adam | never worse beyond noise; wins on hard tasks; smallest variance |
| **PURE** | `DAEGOptimizer(cfg)` + SGD (see below) | hard/complex tasks, quality over speed | champion on CIFAR-10/100; 1.4-2.7× slower; mid-pack on easy tabular |
| **Resonant** | `ResonantDAEG(params, lr)`, `step(x_current=x)` | when old knowledge must not be damaged | zero forgetting on sequential tasks — at the price of slower uptake of new ones |
| **Fisher** | `use via daeg.fisher` | — | mechanism verified; no measured retention gain → keep off |
| **Meta-tuner** | `use_meta_tuner=True` | — | no benefit on any tested scenario incl. noisy labels → keep off |
| **Psyche** | `PsycheHypernetwork` + callback | cognitive telemetry of training | metrics layer; no accuracy claims |
| **Studio** | `from daeg.studio import TelemetryRecorder, write_dashboard` | monitoring any torch training | per-step states/lr/loss, alerts, offline HTML dashboard |
| **Fast engine** | `daeg._fast_engine` | — | verified equivalent to reference & faster; becomes PURE's default in v2.3 |

### PURE usage

```python
from daeg import DAEGOptimizer, CONFIG_DEFAULT
import copy, torch

cfg = copy.deepcopy(CONFIG_DEFAULT)
cfg['training']['total_steps'] = total_steps
daeg = DAEGOptimizer(cfg)
sgd  = torch.optim.SGD(model.parameters(), lr=cfg['model_params']['base_lr'],
                       momentum=cfg['model_params']['mu'])

for step, (x, y) in enumerate(dataloader):
    sgd.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    probs = torch.softmax(logits, dim=1).mean(0).detach()
    for p in model.parameters():
        if p.grad is not None:
            p.grad = daeg.modulate_gradient(p.grad, probs, float(loss),
                                            step / total_steps, id(p))
    sgd.step()
```

### Studio (telemetry) usage

```python
from daeg.studio import TelemetryRecorder, write_dashboard

rec = TelemetryRecorder(optimizer, tier="pro")
# in the loop, after optimizer.step():
rec.record(loss.item())
# after training:
write_dashboard(rec.rows, "run.html", tier="pro")  # standalone offline HTML
```

## Benchmarks (reproduce every number)

```bash
python benchmarks/full_benchmark.py --smoke              # plumbing check, CPU
python benchmarks/full_benchmark.py                      # CIFAR-10/100 + covtype
python benchmarks/full_benchmark.py --label-noise 0.2    # corrupted-labels regime
python benchmarks/split_cifar_continual.py               # sequential-task retention
python benchmarks/finetune_transformer.py                # DistilBERT fine-tune
```

All benchmarks stream incremental CSVs and resume via skip-logic —
point `--results-dir` at persistent storage.

## Tests

```bash
python -m pytest -q            # 94 tests
```

CI runs the full suite on every push.

## Contact

itorusat@gmail.com
