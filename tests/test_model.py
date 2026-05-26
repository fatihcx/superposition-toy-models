"""Minimal sanity checks — run with: python -m pytest  (or python tests/test_model.py)."""
import numpy as np
from superposition import ToyModel, make_data_fn, importance_vector, feature_dimensionality 


def test_shapes():
    m = ToyModel(n_features=8, n_hidden=3, seed=0)
    X = make_data_fn(8, 0.2, seed=1)(16)
    out, pre = m.forward(X)
    assert out.shape == (16, 8) and pre.shape == (16, 8)
    assert m.hidden(X).shape == (16, 3)


def test_training_reduces_loss():
    n = 10
    mdl = ToyModel(10, 4, seed=0)
    imp = importance_vector(n, 0.9)
    data = make_data_fn(n, 0.1, seed=2)
    before = mdl.loss(data(4096), imp)
    mdl.fit(data, imp, steps=1500)
    after = mdl.loss(data(4096), imp)
    assert after < before * 0.6, (before, after)


def test_dimensionality_range():
    m = ToyModel(12, 5, seed=0)
    D = feature_dimensionality(m)
    assert D.shape == (12,) and np.all(D >= 0) and np.all(D <= 1 + 1e-6)


if __name__ == "__main__":
    test_shapes(); test_training_reduces_loss(); test_dimensionality_range()
    print("All tests passed.")
