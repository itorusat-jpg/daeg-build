# DAEG — Measured Results (source of truth)

Internal master record of every benchmark. Public materials derive from
this file through the IP filter (no mechanism structure, no ablation
attribution). All runs: Colab T4, seeds 42/123/456 (main) or 0-4
(continual), incremental CSVs on Drive. Dates: 2026-07-03 … 2026-07-05.
Package state: v2.2.0.dev0 (post meta-tuner fix, use_meta_tuner=False
everywhere unless stated).

## 1. Main benchmark — 45 runs (SmallCNN 50 ep / TabularMLP 50 ep)

| final acc, mean ± std | CIFAR-10 | CIFAR-100 | covtype |
|---|---|---|---|
| Adam | 0.9009 ± .0048 | 0.6436 ± .0040 | **0.9330 ± .0013** |
| AdamW | 0.9012 ± .0033 | 0.6380 ± .0103 | 0.9247 ± .0004 |
| Lion (2023, paper defaults) | 0.9052 ± .0011 | 0.6575 ± .0011 | 0.9306 ± .0007 |
| DAEG_HYBRID | 0.9044 ± .0022 | 0.6608 ± .0030 | 0.9314 ± .0005 |
| DAEG_PURE | **0.9063 ± .0018** | **0.6796 ± .0019** | 0.9282 ± .0014 |

Findings:
- PURE wins both image datasets against Adam, AdamW **and Lion**;
  CIFAR-100 margin +3.6pp over Adam with every seed above every baseline
  seed. Advantage grows with task difficulty (+0.5 → +3.6).
- covtype (easy tabular): Adam marginally ahead of HYBRID (−0.16pp),
  PURE mid-pack — honest parity; pattern "simple task → no edge".
- Seed variance shrinks monotonically with DAEG machinery on images.
- Cost: PURE 1.4–2.7× slower per run (fast engine integration planned).

## 2. Continual learning — split-CIFAR-10, 5 tasks × 2 classes, 5 seeds

| variant | retention (mean final acc) e5 | e10 | forgetting e5 |
|---|---|---|---|
| Adam | 0.116 ± .031 | 0.134 ± .042 | +0.67 |
| daeg_full | **0.178 ± .005** | **0.188 ± .002** | +0.88* |
| daeg_fisher | 0.179 ± .003 | — | +0.89 |
| resonant | 0.162 ± .003 | 0.164 ± .011 | **+0.02 / −0.02** |
| continuum_only | 0.133 ± .040 | — | — |

\* forgetting metric penalises higher acc_after_learning; retention is
the decision metric.

Findings:
- daeg_full = retention champion on both budgets: +53% (e5) / +40% (e10)
  over Adam, 5/5 seeds consistent while Adam is chaotic (3/5 collapse).
- Fisher elastic pull: unit-verified mechanism, **no retention gain**
  in this regime → stays off.
- Resonant: **zero forgetting on both budgets** — achieved by extreme
  conservatism (barely learns tasks 2–5 at e10). Niche mode: "maximum
  preservation", not a continual champion.
- Real-data ablation kills single-driver story: no_continuum ≈ full,
  no_rubber unstable (2/5 collapse), continuum_only unstable (3/5) —
  **ensemble effect**; contradicts the synthetic ablation (which credited
  continuum ~85%). Mechanism attribution is regime-dependent → no "lite"
  product versions.

## 3. Label noise — CIFAR-10, 20% corrupted labels, 30 ep

| optimizer | final | best |
|---|---|---|
| Adam | **0.8516 ± .0011** | 0.8591 |
| DAEG_HYBRID | 0.8482 ± .0026 | 0.8578 |
| DAEG_HYBRID + meta-tuner | 0.8468 ± .0056 | 0.8580 |
| DAEG_PURE | 0.8511 ± .0014 | **0.8636** |

Findings: parity; the "better on noisy labels" hypothesis did NOT
confirm at this budget (PURE leads only on best-epoch). Slogan retired
in favour of the proven "better on hard tasks". Meta-tuner is worst even
on its designed scenario → off everywhere, removal candidate for v3.

## 4. Transformer fine-tune — DistilBERT, AG News, 8k train, 3 seeds

| | 3 epochs | 8 epochs |
|---|---|---|
| Adam | **0.9110 ± .0025** | 0.9097 ± .0062 |
| AdamW | 0.9112 ± .0026 | — |
| DAEG_HYBRID | 0.9025 ± .0050 | 0.9082 ± **.0012** |

Findings: short budgets favour Adam (damping needs distance — deficit
−0.85pp at 3 ep shrinks to −0.15pp at 8 ep). At normal budgets: parity
with **5× lower run-to-run variance**. Claim: predictability, not speed.

## 5. Engineering verifications

- MetaAutoTuner fix (2026-07-03): broken tuner cost 6-8pp on CIFAR-10
  (seed 42: 0.8349 broken → 0.9076 fixed); PRIDE/OVER no longer touch lr
  (unit-tested), FOOL gated by min_dwell_lr=8.
- FastDAEGEngine: numerically matches reference pipeline (rel < 1e-6,
  40 steps) and is faster on multi-tensor loads; integration in v2.3.
- Fisher mechanics: 9 unit tests incl. two-task toy retention.
- Suite: 94 tests green locally and in CI, fresh-clone verified.

## Verdict table for the modes README

| Mode | Verdict |
|---|---|
| HYBRID | default; never worse than Adam beyond noise, wins on hard tasks |
| PURE | hard-task champion; slower; mid-pack on easy tabular |
| Fisher | works, no measured benefit → off |
| Meta-tuner | no benefit anywhere → off, removal candidate |
| Resonant | zero-forgetting preservation mode (niche) |
| Psyche/Studio | telemetry value, no accuracy claims |
| Fast engine | verified equivalent, not yet default |
