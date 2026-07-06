# INTERNAL — ablation details (do not publish)

**Not for public materials.** This file names which mechanism drives the
forgetting reduction and the structure of the damping factor — exactly
the information a competitor would need. Public materials may only say:
"an internal damping mechanism, identified via ablation".

Source: `continual_ablation.py`, 5 seeds, 3 tasks x 200 steps (2026-07-03).

g_daeg = state_damp * gamma_rubber * continuum_alpha; each factor
neutralised individually:

| Variant | Forgetting |
|---|---|
| Adam (baseline) | +0.601 ± 0.028 |
| DAEG full | +0.293 ± 0.032 |
| без continuum | +0.550 ± 0.027 |
| без state-damping | +0.343 ± 0.033 |
| без rubber | +0.295 ± 0.032 |
| только continuum | +0.346 ± 0.034 |
| только state-damping | +0.552 ± 0.028 |
| только rubber | +0.599 ± 0.031 |

Conclusion: **the Continuum active-depth damping is the driver** (alone it
captures ~85% of the effect), state damping adds a small secondary
contribution, auto-rubber contributes nothing to forgetting reduction on
this benchmark. Fisher memory is not even active in HYBRID — the effect
comes from the lightweight part of the pipeline.
