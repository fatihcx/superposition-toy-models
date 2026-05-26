"""ReLU-output toy model of superposition.

A minimal, dependency-light reimplementation of the central model from
Elhage et al., *Toy Models of Superposition* (Anthropic, 2022). The model
reconstructs sparse, weighted features through a linear bottleneck whose
dimensionality is smaller than the number of features:

    h    = W x                  hidden representation,  dim = n_hidden
    xhat = ReLU(Wᵀ h + b)       reconstruction,         dim = n_features

with W shared (tied) between encoder and decoder. Training minimises the
importance-weighted reconstruction error

    L = E_x [ Σ_i  importance_i · (xhat_i − x_i)² ].

Gradients are derived analytically (no autograd dependency) and optimised
with Adam. When features are sparse, the model packs more of them than it
has dimensions — representing them in *superposition* — which is what the
analysis utilities in ``analyze.py`` quantify.
"""
from __future__ import annotations
import numpy as np


class ToyModel:
    def __init__(self, n_features: int, n_hidden: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_features = n_features
        self.n_hidden = n_hidden
        # Small random init; columns of W are the per-feature directions.
        self.W = rng.normal(0.0, 1.0, size=(n_hidden, n_features)) / np.sqrt(n_features)
        self.b = np.zeros(n_features)

    # ── forward ──────────────────────────────────────────────────────────
    def hidden(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W.T

    def forward(self, X: np.ndarray):
        pre = self.hidden(X) @ self.W + self.b
        return np.maximum(pre, 0.0), pre

    def loss(self, X: np.ndarray, importance: np.ndarray) -> float:
        out, _ = self.forward(X)
        return float(np.mean(np.sum(importance * (out - X) ** 2, axis=1)))

    # ── training (analytic gradients + Adam) ─────────────────────────────
    def fit(self, data_fn, importance, *, steps=10_000, batch=1024, lr=1e-2,
            beta1=0.9, beta2=0.999, eps=1e-8, log_every=0):
        mW = np.zeros_like(self.W); vW = np.zeros_like(self.W)
        mb = np.zeros_like(self.b); vb = np.zeros_like(self.b)
        history = []
        for t in range(1, steps + 1):
            X = data_fn(batch)
            H = X @ self.W.T                       # [B, m]
            pre = H @ self.W + self.b              # [B, n]
            out = np.maximum(pre, 0.0)
            mask = (pre > 0.0)
            B = X.shape[0]
            G = (2.0 / B) * importance * (out - X) * mask          # dL/dpre, [B, n]
            # dL/dW has two contributions because W is tied (encoder & decoder):
            dW = H.T @ G + self.W @ G.T @ X                        # [m, n]
            db = G.sum(axis=0)                                     # [n]
            # Adam update
            mW = beta1 * mW + (1 - beta1) * dW; vW = beta2 * vW + (1 - beta2) * dW * dW
            mb = beta1 * mb + (1 - beta1) * db; vb = beta2 * vb + (1 - beta2) * db * db
            self.W -= lr * (mW / (1 - beta1 ** t)) / (np.sqrt(vW / (1 - beta2 ** t)) + eps)
            self.b -= lr * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)
            if log_every and (t == 1 or t % log_every == 0):
                history.append((t, self.loss(X, importance)))
        return history
