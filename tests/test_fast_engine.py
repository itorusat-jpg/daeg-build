"""Verification-matrix coverage for daeg/_fast_engine.py (previously
written but never wired or tested): numerical equivalence with the
reference DAEGPort pipeline and the promised speed advantage."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import copy
import time

import numpy as np

from daeg._engine import DAEGPort
from daeg._fast_engine import FastDAEGEngine
from daeg.configs import CONFIG_DEFAULT


def _cfg(total_steps=200):
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = total_steps
    return cfg


def _run_pair(n_steps=40, n_params=64, seed=0):
    rng = np.random.default_rng(seed)
    port = DAEGPort(_cfg())
    fast = FastDAEGEngine(_cfg(), total_params=n_params)
    outs_port, outs_fast = [], []
    for t in range(1, n_steps + 1):
        g = rng.normal(0, 0.1, n_params)
        probs = rng.dirichlet(np.ones(4))
        loss = float(1.0 / t)
        rhythm = t / n_steps
        outs_port.append(port.modulate(g.copy(), probs, loss, rhythm, "p0"))
        outs_fast.append(fast.step(g.copy(), probs, loss, rhythm))
    return np.array(outs_port), np.array(outs_fast)


def test_outputs_finite_and_bounded():
    outs_port, outs_fast = _run_pair()
    assert np.isfinite(outs_port).all() and np.isfinite(outs_fast).all()
    # R2 harmonic ceiling: modulated grads clipped to [-phi, phi]
    phi = 1.61803398875
    assert np.abs(outs_fast).max() <= phi + 1e-9
    assert np.abs(outs_port).max() <= phi + 1e-9


def test_fast_engine_matches_reference_port():
    """The fast engine claims to be a vectorised twin of DAEGPort.modulate.
    Same inputs, single param tensor, no Fisher -> outputs must match."""
    outs_port, outs_fast = _run_pair()
    max_abs = float(np.max(np.abs(outs_port - outs_fast)))
    denom = float(np.max(np.abs(outs_port)) + 1e-12)
    rel = max_abs / denom
    assert rel < 1e-6, (
        f"fast engine diverges from reference: max_abs={max_abs:.3e} "
        f"rel={rel:.3e}")


def test_fast_engine_is_actually_faster():
    """One flat call must beat N per-tensor modulate calls (the reason
    the engine exists). Loose 1.5x bar to stay CI-stable."""
    n_tensors, per_tensor = 20, 500
    total = n_tensors * per_tensor
    rng = np.random.default_rng(1)
    grads = [rng.normal(0, 0.1, per_tensor) for _ in range(n_tensors)]
    flat = np.concatenate(grads)
    probs = np.array([0.25, 0.25, 0.25, 0.25])

    port = DAEGPort(_cfg())
    t0 = time.perf_counter()
    for step in range(30):
        for i, g in enumerate(grads):
            port.modulate(g, probs, 1.0, (step + 1) / 30, f"p{i}")
    t_port = time.perf_counter() - t0

    fast = FastDAEGEngine(_cfg(), total_params=total)
    t0 = time.perf_counter()
    for step in range(30):
        fast.step(flat, probs, 1.0, (step + 1) / 30)
    t_fast = time.perf_counter() - t0

    assert t_fast * 1.5 < t_port, (
        f"fast engine not faster: fast={t_fast:.3f}s port={t_port:.3f}s")
