# Map manifests and diagnostics

Metadata of the fitted maps. The weights are not included. The manifest format is described in
[docs/mappers.md](../docs/mappers.md#bundle-format).

| Directory | Contents |
|---|---|
| `cross_family/` | one manifest per direction, transport (`endpoint`, `index_aligned`, `none`) and k (1, 2, 4, 8, 12, all), plus two same-family controls. `mlp_bundles_manifest.json` describes the first residual MLP fit |
| `reproduce/` | Qwen3-8B → Qwen3-32B manifests for k = 1, 12 and all, and R² matrices |
| `r2_diagnostics/` | R² of every single-source-layer map, per role, on train and validation documents |

For Llama→Qwen, the `index_aligned` and `none` diagnostics are identical. The two rules differ only in how they treat receiver special
tokens, and Qwen3 adds none.

Regenerate with `uv run python scripts/run_cross_family.py fit`; see [docs/reproducibility.md](../docs/reproducibility.md).
