"""
tests/test_memory_overflow_fix.py

Регрессионный тест на баг, обнаруженный в реальном Kaggle-бенчмарке:
RuntimeWarning: overflow encountered in scalar power/divide
в daeg/memory.py при длинных обучающих прогонах (CIFAR-10, ~19500 шагов).

Причина: self.phi ** exponent растёт без ограничения по мере роста
current_step. Исправление: exponent капается на _MAX_GROWTH_EXPONENT,
а calculate_balance защищена от non-finite значений.
"""
import warnings
import copy
import torch
import torch.nn as nn

from daeg import DAEGOptimizer, CONFIG_DEFAULT
from daeg.memory import DAEGMemory


def test_memory_growth_capped():
    """update_growth() не должен производить inf даже после огромного числа шагов."""
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    mem = DAEGMemory(cfg)
    mem.tau_m = 10.0
    for _ in range(1_000_000):
        vol = mem.update_growth()
    assert vol < float('inf')
    assert vol == vol  # not NaN


def test_calculate_balance_handles_huge_volume():
    """calculate_balance() должен вернуть валидный float даже при огромном memory_volume."""
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    mem = DAEGMemory(cfg)
    mem.memory_volume = 1e300
    factor = mem.calculate_balance(confidence=0.01)
    assert factor == factor  # not NaN
    assert factor < float('inf')


def test_long_training_run_no_overflow_warning():
    """
    Воспроизводит масштаб реального Kaggle-прогона (~20000 шагов SGD)
    и проверяет отсутствие RuntimeWarning из memory.py.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings('error', category=RuntimeWarning)

        cfg = copy.deepcopy(CONFIG_DEFAULT)
        cfg['training']['total_steps'] = 20000
        daeg  = DAEGOptimizer(cfg)
        model = nn.Linear(16, 4)
        sgd   = torch.optim.SGD(model.parameters(), lr=1e-2)

        for step in range(20000):
            x = torch.randn(8, 16)
            sgd.zero_grad()
            logits = model(x)
            loss   = nn.CrossEntropyLoss()(logits, torch.randint(0, 4, (8,)))
            loss.backward()
            probs = torch.softmax(logits, dim=1).mean(0).detach()
            for p in model.parameters():
                if p.grad is not None:
                    p.grad = daeg.modulate_gradient(
                        p.grad, probs, float(loss), step / 20000, id(p))
            sgd.step()

        for p in model.parameters():
            assert not torch.isnan(p).any()
