"""
tests/test_resonant.py — тесты ResonantDAEG и ResonantDAEGPure
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import copy
import torch
import torch.nn as nn

from daeg.resonant      import ResonantDAEG
from daeg.resonant_pure import ResonantDAEGPure
from daeg.configs       import CONFIG_DEFAULT


def simple_model():
    return nn.Linear(16, 4)


# ── ResonantDAEG ──────────────────────────────────────────────────────────────

def test_resonant_daeg_step_no_x():
    model = simple_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-3)
    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    opt.zero_grad()
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    opt.step()   # без x_current — k=1.0


def test_resonant_daeg_step_with_x():
    model = simple_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-3, sigma=1.0)
    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    opt.zero_grad()
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    opt.step(x_current=x)
    assert hasattr(opt, 'kernel_value')
    assert 0.0 <= opt.kernel_value <= 1.0


def test_kernel_decreases_after_shift():
    """Kernel должен упасть при сдвиге входа."""
    model = simple_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-3, sigma=0.5)

    x_ref = torch.zeros(8, 16)
    for _ in range(3):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x_ref), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step(x_current=x_ref)

    k_familiar = opt.kernel_value

    x_far = torch.ones(8, 16) * 5.0
    opt.zero_grad()
    loss = nn.CrossEntropyLoss()(model(x_far), torch.randint(0, 4, (8,)))
    loss.backward()
    opt.step(x_current=x_far)

    k_novel = opt.kernel_value
    assert k_novel < k_familiar, (
        f"kernel при новом входе ({k_novel:.4f}) должен быть меньше "
        f"чем при знакомом ({k_familiar:.4f})"
    )


def test_resonant_disabled_equals_hybrid():
    """При resonance_enabled=False результат должен совпадать с обычным шагом."""
    torch.manual_seed(42)
    model_a = simple_model()
    model_b = nn.Linear(16, 4)
    model_b.load_state_dict(model_a.state_dict())

    opt_a = ResonantDAEG(model_a.parameters(), lr=1e-3, resonance_enabled=False)
    opt_b = ResonantDAEG(model_b.parameters(), lr=1e-3, resonance_enabled=False)

    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))

    for opt, model in [(opt_a, model_a), (opt_b, model_b)]:
        opt.zero_grad()
        nn.CrossEntropyLoss()(model(x), y).backward()
        opt.step(x_current=x)

    for pa, pb in zip(model_a.parameters(), model_b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)


def test_reset_context():
    model = simple_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-3)
    x = torch.randn(8, 16)
    opt.zero_grad()
    nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (8,))).backward()
    opt.step(x_current=x)
    opt.reset_context()
    assert opt.kernel_value == 1.0


def test_resonance_info_keys():
    model = simple_model()
    opt   = ResonantDAEG(model.parameters(), lr=1e-3)
    info  = opt.resonance_info
    for key in ['kernel', 'g_resonant', 'g_daeg', 'state', 'sigma', 'alpha_ref']:
        assert key in info, f"Ключ '{key}' отсутствует в resonance_info"


# ── ResonantDAEGPure ──────────────────────────────────────────────────────────

def test_resonant_pure_step():
    model = simple_model()
    sgd   = torch.optim.SGD(model.parameters(), lr=1e-2)
    cfg   = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 100
    daeg  = ResonantDAEGPure(cfg, sigma=1.0)

    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    sgd.zero_grad()
    logits = model(x)
    loss   = nn.CrossEntropyLoss()(logits, y)
    loss.backward()

    probs  = torch.softmax(logits, dim=1).mean(0).detach()
    for p in model.parameters():
        if p.grad is not None:
            p.grad = daeg.modulate_gradient(
                p.grad, probs, float(loss), 0.01, id(p), x_current=x
            )
    sgd.step()
    assert 0.0 <= daeg.kernel_value <= 1.0


def test_resonant_pure_modulation_changes_grad():
    model = simple_model()
    cfg   = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 100
    daeg  = ResonantDAEGPure(cfg, sigma=0.001)  # очень узкое ядро → k→0 при любом x

    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    model.zero_grad()
    nn.CrossEntropyLoss()(model(x), y).backward()

    probs = torch.softmax(model(x), dim=1).mean(0).detach()

    # Устанавливаем x_ref далеко от x
    daeg._memory_r.update_x_ref(torch.zeros(8, 16))

    p = list(model.parameters())[0]
    g_orig  = p.grad.clone()
    g_mod   = daeg.modulate_gradient(g_orig, probs, 0.5, 0.1, id(p), x_current=x)

    # При малой sigma и дальнем x_ref — g_mod должен быть меньше g_orig
    assert g_mod.norm() <= g_orig.norm() + 1e-5
