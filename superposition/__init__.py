"""Toy models of superposition — a compact, dependency-light study of how
neural networks represent more features than they have dimensions."""
from .model import ToyModel
from .data import make_data_fn, importance_vector
from .analyze import gram_matrix, feature_norms, feature_dimensionality

__all__ = [
    "ToyModel", "make_data_fn", "importance_vector",
    "gram_matrix", "feature_norms", "feature_dimensionality",
]
