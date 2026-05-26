"""Reproduce the core superposition phenomena and save figures to ``figures/``.

Run:  python -m scripts.run_experiments
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from superposition import (ToyModel, make_data_fn, importance_vector,
                           gram_matrix, feature_dimensionality)

ACCENT = "#2B4D7A"; GOLD = "#8A6520"; INK = "#1A1C20"; MUTE = "#6B7080"
FIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#B5B0A0", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTE, "ytick.color": MUTE,
    "axes.titlecolor": INK, "figure.dpi": 120,
})


def train(n_features, n_hidden, density, *, steps=8000, seed=0, decay=0.9):
    model = ToyModel(n_features, n_hidden, seed=seed)
    imp = importance_vector(n_features, decay=decay)
    model.fit(make_data_fn(n_features, density, seed=seed + 1), imp, steps=steps)
    return model, imp


def fig_gram_vs_sparsity(densities, n_features=20, n_hidden=5):
    fig, axes = plt.subplots(1, len(densities), figsize=(2.5 * len(densities), 2.9))
    for ax, d in zip(axes, densities):
        model, _ = train(n_features, n_hidden, d)
        G = gram_matrix(model)
        vmax = np.abs(G).max()
        im = ax.imshow(G, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"density = {d:g}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(r"Feature Gram matrix $W^\top W$ as inputs become sparser "
                 r"(off-diagonal = superposition)", y=1.02, fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    fig.savefig(os.path.join(FIG, "gram_vs_sparsity.png"), bbox_inches="tight")
    plt.close(fig)
    print("  saved gram_vs_sparsity.png")


def fig_packing_vs_sparsity(n_features=40, n_hidden=10):
    densities = np.geomspace(1.0, 0.01, 14)
    total_dim, represented = [], []
    for d in densities:
        model, _ = train(n_features, n_hidden, float(d), steps=6000)
        D = feature_dimensionality(model)
        total_dim.append(D.sum())
        represented.append(int(np.sum(np.linalg.norm(model.W, axis=0) > 0.1)))
    inv = 1.0 / densities
    fig, ax1 = plt.subplots(figsize=(6.4, 4.0))
    ax1.plot(inv, represented, "o-", color=ACCENT, lw=1.8, ms=5,
             label="features represented (‖$W_i$‖ > 0.1)")
    ax1.axhline(n_hidden, ls="--", color=MUTE, lw=1, label=f"hidden dimensions = {n_hidden}")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"sparsity  $1/\mathrm{density}$")
    ax1.set_ylabel("number of features represented", color=ACCENT)
    ax1.tick_params(axis="y", labelcolor=ACCENT)
    ax2 = ax1.twinx()
    ax2.plot(inv, total_dim, "s-", color=GOLD, lw=1.6, ms=4, alpha=0.9,
             label=r"$\sum_i D_i$ (used capacity)")
    ax2.set_ylabel(r"total dimensionality $\sum_i D_i$", color=GOLD)
    ax2.tick_params(axis="y", labelcolor=GOLD)
    ax1.set_title(f"A {n_hidden}-D bottleneck stores far more than {n_hidden} sparse features")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "packing_vs_sparsity.png"), bbox_inches="tight")
    plt.close(fig)
    print("  saved packing_vs_sparsity.png")


def fig_geometry_2d(n_features=6, densities=(1.0, 0.1, 0.02)):
    fig, axes = plt.subplots(1, len(densities), figsize=(3.2 * len(densities), 3.2))
    for ax, d in zip(axes, densities):
        model, imp = train(n_features, 2, float(d), steps=10000, decay=1.0)
        W = model.W  # [2, n_features]
        for i in range(n_features):
            ax.annotate("", xy=(W[0, i], W[1, i]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.6))
        lim = np.abs(W).max() * 1.2 + 1e-6
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal"); ax.axhline(0, color="#DDD8C8", lw=0.8)
        ax.axvline(0, color="#DDD8C8", lw=0.8)
        ax.set_title(f"density = {d:g}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Learned feature directions in a 2-D bottleneck "
                 "(sparser inputs ⇒ features share space as a polygon)", y=1.03, fontsize=11)
    fig.savefig(os.path.join(FIG, "feature_geometry_2d.png"), bbox_inches="tight")
    plt.close(fig)
    print("  saved feature_geometry_2d.png")


if __name__ == "__main__":
    np.random.seed(0)
    print("Running superposition experiments ...")
    fig_gram_vs_sparsity([1.0, 0.3, 0.1, 0.03, 0.01])
    fig_packing_vs_sparsity()
    fig_geometry_2d()
    print("Done. Figures in figures/.")
