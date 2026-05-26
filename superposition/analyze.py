"""Interpretability utilities for the trained toy model.

The Gram matrix Gᵢⱼ = Wᵢ·Wⱼ is the central object: its diagonal is how much
"room" each feature is given, and its off-diagonal entries are the
interference between features forced to share directions (superposition).
"""
from __future__ import annotations
import numpy as np


def gram_matrix(model) -> np.ndarray:
    """Wᵀ W — pairwise dot products of feature directions."""
    return model.W.T @ model.W


def feature_norms(model) -> np.ndarray:
    """‖Wᵢ‖ — how strongly each feature is represented."""
    return np.linalg.norm(model.W, axis=0)


def feature_dimensionality(model) -> np.ndarray:
    """Per-feature dimensionality Dᵢ (Elhage et al., 2022).

        Dᵢ = ‖Wᵢ‖⁴ / Σⱼ (Wᵢ·Wⱼ)²

    Dᵢ ≈ 1 ⇒ the feature owns a dimension; Dᵢ < 1 ⇒ it shares dimensions with
    others. Σᵢ Dᵢ ≈ n_hidden when the bottleneck is used efficiently.
    """
    M = model.W.T @ model.W
    diag = np.diag(M)
    return diag ** 2 / (np.sum(M ** 2, axis=1) + 1e-12)
