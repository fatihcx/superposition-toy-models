"""Synthetic sparse-feature data.

Each feature fires independently with probability ``density``; when active it
takes a value in U[0, 1], otherwise zero. Lower density ⇒ sparser inputs,
which is the regime in which superposition emerges.
"""
from __future__ import annotations
import numpy as np


def make_data_fn(n_features: int, density: float, seed: int = 0):
    rng = np.random.default_rng(seed)

    def data_fn(batch: int) -> np.ndarray:
        active = rng.random((batch, n_features)) < density
        values = rng.random((batch, n_features))
        return (active * values).astype(np.float64)

    return data_fn


def importance_vector(n_features: int, decay: float = 0.9) -> np.ndarray:
    """Geometrically decaying feature importance (feature 0 most important)."""
    return decay ** np.arange(n_features)
