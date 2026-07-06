"""tests/test_psyche.py"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from daeg.psyche import PsycheHypernetwork, PsycheConfig


def test_step_returns_keys():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    r = p.step()
    for key in ['state', 'thought', 'consciousness', 'emotion', 'hamiltonian']:
        assert key in r


def test_consciousness_type():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    for _ in range(10):
        r = p.step()
    assert isinstance(r['consciousness'], float)


def test_emotion_keys():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    r = p.step(stimulus=np.random.randn(8))
    for k in ['valence', 'arousal', 'drive']:
        assert k in r['emotion']


def test_daeg_confidence_range():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    for _ in range(20):
        p.step()
    c = p.daeg_confidence()
    assert 0.0 < c <= 1.0


def test_daeg_state_signal_valid():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    valid = {"PRIDE","OVER","FOOL","UNCERT","BALANCE","LEARN"}
    for _ in range(30):
        p.step()
    assert p.daeg_state_signal() in valid


def test_g_daeg_integration():
    p = PsycheHypernetwork(PsycheConfig(dim=8, daeg_integration=True))
    r = p.step(g_daeg=0.5)
    assert r['g_daeg'] == 0.5


def test_no_nan():
    p = PsycheHypernetwork(PsycheConfig(dim=16))
    for i in range(100):
        stim = np.random.randn(16) if i % 3 == 0 else None
        r = p.step(stimulus=stim)
    assert not np.isnan(r['state']).any()
    assert not np.isnan(r['thought']).any()
