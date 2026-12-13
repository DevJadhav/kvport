# Mappers

A mapper turns transported, RoPE-stripped source KV into receiver KV. The published results use one ridge
regression per receiver head.

## Ridge

For receiver layer *t*, head *h* and role *r* ∈ {K, V}:

```text
W = (XᵀX + λI)⁻¹ XᵀY        b = ȳ − Wᵀx̄        λ = 0.01
```

- `X` (`[N, k·H_s·D]`) concatenates all heads of the *k* selected source layers in `(layer, head, dim)` order. K maps
  read source keys and V maps read source values.
- `Y` (`[N, D]`) is the receiver head. `X` and `Y` are centered, so each map has a bias.
- Calibration uses every fourth token position of 500 documents.
- `XᵀX` and `XᵀY` accumulate in `float64`. `XᵀX` is shared by the eight heads of a layer.
- The inverse is never formed. `solve_ridge` uses a Cholesky solve and falls back to a spectral pseudo-inverse if
  the condition number exceeds 1e12.

### Selecting source layers

One single-layer ridge is fitted for every (source layer, receiver layer) pair and scored on the selection split:

```text
R² = 1 − ||Y − Ŷ||² / ||Y − Ȳ||²
```

The K and V scores are averaged, and each receiver layer takes the *k* best source layers (`top_k_layers`; ties go to
the lower index). Selection refuses the test split.

Bundles were fitted for k = 1, 2, 4, 8, 12 and all. The choice of 12 comes from the within-family run
(Qwen3-8B → Qwen3-32B, perplexity relative to native prefill, lower is better):

| k | Prefix-perplexity ratio |
|---|---|
| 1 | 1.354 |
| 12 | 1.155 |
| all (36) | 1.446 |

## Other mapper types

| Type | Definition | Status |
|---|---|---|
| `ridge` | above | used for all headline results |
| `residual_mlp` | `ŷ = ridge(x) + α·g(x, ridge(x))`, two 1024-unit ReLU layers, last layer initialized to zero | evaluated on a band of layers; ridge kept |
| `paper_mlp` | two 1024-unit ReLU layers, no ridge term | module and unit tests only |
| `lowrank` | truncated SVD of a fitted `W` | storage utility; no transfer result |
| `kronecker` | nearest `P ⊗ D` to a fitted `W` | storage utility; no transfer result |

Training the residual MLP on receiver layers 8–15 (three seeds, MSE loss) changed recovery from 0.348 to 0.345 for
Qwen→Llama and from 0.753 to 0.759 for Llama→Qwen. The second change is not significant (Wilcoxon p = 0.078, against a
per-direction threshold of 0.025). These values use the earlier truncated source cache, so compare them only with each
other ([`residual_mlp_band_eval.json`](../artifacts/manifests/residual_mlp_band_eval.json)).

## Configuration

Files in `configs/mapper/` follow `MapperConfig` in `src/kvport/config.py`, except `residual_mlp_band.yaml`, which records
the layer-band experiment. They describe mapper settings for the library; the cloud stages do not read them. Note that
they set `top_k: 8`, while the published maps use k = 12, which comes from
[`configs/reproduce/qwen3_8b_to_32b.yaml`](../configs/reproduce/qwen3_8b_to_32b.yaml) and the stage code.

## Bundle format

A bundle is a manifest, `<name>.json`, and a weights file, `<name>.safetensors`. Cross-family names follow
`{source}_to_{receiver}__{transport}__k{k}`.

| Manifest key | Meaning |
|---|---|
| `transport`, `k`, `lambda` | fit settings |
| `l_t`, `h_t` | receiver layers and KV heads |
| `d_in`, `d_out` | input width `k · H_s · D` and output width `D` |
| `topk` | selected source layers for each receiver layer |
| `keys` | map names, `l{layer}_h{head}_{K or V}` |
| `n_params`, `sha256` | parameter count and hash of the weights file |
| `feature_layout_hash` | identifier of the feature order |
| `intercept_policy` | `fit` when maps have a bias |
| `model_revisions`, `parent_hashes` | provenance |

The within-family manifests in `bundles/reproduce/` predate `l_t`, `h_t`, `d_in` and `d_out`; `load_bundle` infers the
layer count for them. Weights are `float32`: `W_<key>` with shape `[d_in, d_out]` and `b_<key>` with shape `[d_out]`.

Weights are not stored in this repository. A k = 12 Qwen→Llama bundle has 805,371,904 parameters, about 3.2 GB. See
[reproducibility.md](reproducibility.md) to regenerate them.

## API

```python
import numpy as np

from kvport.mappers import MapperBundle, RidgeStats, load_bundle, save_bundle, solve_ridge

rng = np.random.default_rng(0)
x = rng.standard_normal((512, 16))
y = x @ rng.standard_normal((16, 4)) + 1.0

stats = RidgeStats.empty(d_in=16, d_out=4)
stats.add(x, y)  # call once per shard; merge() combines shards
fit = solve_ridge(stats, lam=0.01)

bundle = MapperBundle(k=1, l_t=1, h_t=1, d_in=16, d_out=4, topk=[[0]])
bundle.add(0, 0, "K", fit.weight, fit.bias)
save_bundle(bundle, "demo_bundle/toy")
assert load_bundle("demo_bundle/toy").n_params() == 16 * 4 + 4
```

`load_bundle` verifies the weights hash. For serving, `compile_bundle` stacks a bundle into device tensors and
`fast_map_kv` applies it with two batched matrix products, one for keys and one for values.

## Trade-offs

- The ridge is closed-form and needs no training loop, but `d_in` grows with *k*: the solve is cubic in it and weights
  grow linearly.
- Values fit less well than keys (0.419 against 0.650 for Qwen→Llama). Toward Qwen, mapping only the values lowers test
  recovery to 0.79; mapping only the keys gives 0.97.
- Maps are specific to a direction, a pair of model revisions and a calibration domain. On WikiText-2, next-token
  recovery is 0.80 and 0.79.
