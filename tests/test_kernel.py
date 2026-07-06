"""
tests/test_kernel.py — тесты гауссова ядра DAEGMemory
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from daeg.memory import DAEGMemory

CFG = {
    'meta_regulator': {'phi': 1.618, 'delta_max': 1.0, 'eta': 0.5},
    'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
    'resonance':      {'sigma': 1.0, 'enabled': True},
}


def test_kernel_returns_one_before_init():
    mem = DAEGMemory(CFG)
    x = torch.randn(8, 16)
    assert mem.kernel(x) == 1.0


def test_kernel_one_after_same_input():
    mem = DAEGMemory(CFG)
    x = torch.randn(8, 16)
    mem.update_x_ref(x)
    k = mem.kernel(x)
    assert abs(k - 1.0) < 1e-5, f"kernel должно быть ~1.0 при x==x_ref, получили {k}"


def test_kernel_decreases_with_distance():
    mem = DAEGMemory(CFG)
    x_ref = torch.zeros(8, 16)
    mem.update_x_ref(x_ref)

    k_close = mem.kernel(torch.randn(8, 16) * 0.01)
    k_far   = mem.kernel(torch.randn(8, 16) * 10.0)
    assert k_close > k_far, "kernel ближнего должно быть больше дальнего"


def test_kernel_range():
    mem = DAEGMemory(CFG)
    x = torch.randn(4, 32)
    mem.update_x_ref(x)
    for _ in range(10):
        x_test = torch.randn(4, 32)
        k = mem.kernel(x_test)
        assert 0.0 <= k <= 1.0, f"kernel вне [0,1]: {k}"


def test_kernel_disabled():
    cfg = dict(CFG)
    cfg['resonance'] = {'sigma': 1.0, 'enabled': False}
    mem = DAEGMemory(cfg)
    x = torch.randn(4, 32) * 100
    mem.update_x_ref(torch.zeros(4, 32))
    assert mem.kernel(x) == 1.0, "отключённое ядро должно возвращать 1.0"


def test_x_ref_ema_update():
    mem = DAEGMemory(CFG)
    x0 = torch.zeros(16)
    mem.update_x_ref(x0)
    x1 = torch.ones(16)
    mem.update_x_ref(x1, alpha=0.5)
    # x_ref должен быть 0.5 * 0 + 0.5 * 1 = 0.5
    assert abs(float(mem.x_ref.mean()) - 0.5) < 1e-4


def test_reset_x_ref():
    mem = DAEGMemory(CFG)
    x = torch.randn(8, 16)
    mem.update_x_ref(x)
    assert mem.x_ref is not None
    mem.reset_x_ref()
    assert mem.x_ref is None
    assert mem.kernel(x) == 1.0
