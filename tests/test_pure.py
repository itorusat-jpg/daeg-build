import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import copy
import torch
import torch.nn as nn
from daeg.core import DAEGOptimizer
from daeg.configs import CONFIG_DEFAULT

def test_import():
    from daeg import DAEGOptimizer
    assert DAEGOptimizer is not None

def test_modulate_gradient():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 100
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(8, 4)
    x = torch.randn(4, 8)
    loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,)))
    loss.backward()
    probs = torch.softmax(model(x), dim=1).mean(0).detach()
    for p in model.parameters():
        if p.grad is not None:
            g = daeg.modulate_gradient(p.grad, probs, float(loss), 0.1, id(p))
            assert g is not None
            assert not torch.isnan(g).any()

def test_no_nan():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 50
    daeg = DAEGOptimizer(cfg)
    model = nn.Linear(4, 2)
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2)
    for step in range(20):
        x = torch.randn(8, 4)
        sgd.zero_grad()
        logits = model(x)
        loss = nn.CrossEntropyLoss()(logits, torch.randint(0, 2, (8,)))
        loss.backward()
        probs = torch.softmax(logits, dim=1).mean(0).detach()
        for p in model.parameters():
            if p.grad is not None:
                p.grad = daeg.modulate_gradient(p.grad, probs, float(loss), step/50, id(p))
        sgd.step()
    for p in model.parameters():
        assert not torch.isnan(p).any()
