import numpy as np
from src.metrics import entropy_bits, ensemble_disagreement, confidence_background_proxy

def test_entropy_uniform_binary_is_one_bit():
    assert abs(float(entropy_bits([0.5, 0.5])) - 1.0) < 1e-6

def test_identical_members_have_zero_disagreement():
    p = np.array([[0.8, 0.2], [0.8, 0.2]])
    assert ensemble_disagreement(p) < 1e-8

def test_disagreeing_members_have_positive_disagreement():
    p = np.array([[0.95, 0.05], [0.05, 0.95]])
    assert ensemble_disagreement(p) > 0.5

def test_proxy_sums_to_one():
    p = confidence_background_proxy(2, 0.7, 4)
    assert abs(p.sum() - 1) < 1e-8
    assert p[2] == 0.7
