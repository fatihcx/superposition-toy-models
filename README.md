# Toy Models of Superposition

[![tests](https://github.com/fatihcx/superposition-toy-models/actions/workflows/ci.yml/badge.svg)](https://github.com/fatihcx/superposition-toy-models/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-1A1C20?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1A1C20?style=flat-square&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2B4D7A?style=flat-square)

A compact, dependency-light study of **superposition** — how a neural network can
represent more features than it has dimensions by storing them in overlapping,
non-orthogonal directions. This is a from-scratch reimplementation of the central
model from Elhage et al., *Toy Models of Superposition* (Anthropic, 2022), written
to make the mechanism legible rather than to scale.

The model and its analytic gradients are ~80 lines of NumPy; there is no autograd
or deep-learning dependency, so every step can be read and checked by hand.

---

## The question

A linear bottleneck of width `m` can hold at most `m` orthogonal features. Yet real
networks routinely encode many more directions than they have neurons. The toy model
reconstructs sparse, weighted features through a bottleneck smaller than the feature
count:

```
h    = W x                 # hidden,  dim m
xhat = ReLU(Wᵀ h + b)      # reconstruction, dim n  (n > m)
```

trained on importance-weighted reconstruction error. The object of interest is the
Gram matrix `G = Wᵀ W`: its diagonal shows how much room each feature is given, and
its off-diagonal entries are the interference incurred when features are forced to
share directions.

## What the experiments show

**Sparsity drives superposition.** When inputs are dense, the model behaves like PCA —
it spends its `m` dimensions on the `m` most important features and discards the rest
(clean diagonal). As inputs become sparse, it starts packing additional features into
shared directions, and off-diagonal interference appears.

![Gram matrix across sparsity](figures/gram_vs_sparsity.png)

**A low-dimensional code stores many more features than it has dimensions.** Counting
represented features and summed per-feature dimensionality against sparsity shows the
bottleneck being used well beyond its nominal width once inputs are sparse.

![Packing vs sparsity](figures/packing_vs_sparsity.png)

**The shared directions are structured, not random.** In a 2-D bottleneck the learned
feature directions arrange themselves into regular polygons (antipodal pairs, triangles,
pentagons), trading interference for capacity.

![2-D feature geometry](figures/feature_geometry_2d.png)

## Install & run

```bash
git clone https://github.com/fatihcx/superposition-toy-models.git
cd superposition-toy-models
pip install -r requirements.txt

python -m scripts.run_experiments     # regenerates every figure in figures/
python tests/test_model.py            # sanity checks
```

## Usage

```python
from superposition import ToyModel, make_data_fn, importance_vector, feature_dimensionality

model = ToyModel(n_features=20, n_hidden=5, seed=0)
importance = importance_vector(20, decay=0.9)
data = make_data_fn(n_features=20, density=0.05, seed=1)   # sparse inputs

model.fit(data, importance, steps=8000)
print(feature_dimensionality(model))   # ≈1 ⇒ dedicated dimension, <1 ⇒ shared
```

## Layout 

```
superposition/
  model.py      ReLU-output toy model + analytic gradients (Adam)
  data.py       sparse feature generator + importance weighting
  analyze.py    Gram matrix, feature norms, per-feature dimensionality
scripts/
  run_experiments.py   reproduces the three figures above
tests/
  test_model.py        shape, training, and dimensionality checks
```

## Method notes 

- `Dᵢ = ‖Wᵢ‖⁴ / Σⱼ (Wᵢ·Wⱼ)²` is the per-feature *dimensionality*: 1 when a feature owns
  a direction, smaller when it shares. `Σᵢ Dᵢ ≈ m` when the bottleneck is used efficiently.
- The encoder/decoder weights are tied, so the gradient of `W` has two terms; both are
  derived in `model.py` and exercised by the training test.

## Reference

Elhage, N., Hume, T., Olsson, C., et al. (2022). *Toy Models of Superposition.*
Transformer Circuits Thread. This repository is an independent educational
reimplementation, not affiliated with the original authors.

## License

MIT © 2026 Fatih Çelik
