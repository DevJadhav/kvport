# Artifacts

Stored results behind the paper. The JSON files are unmodified run output, so some keys keep older names, for example
`g5_directions` (per-direction transfer results) and `g6_directions` (residual MLP against ridge).

## `manifests/`

| File | Contents | Written by |
|---|---|---|
| `handoff_eval_<dataset>_full.json` | NLL, recovery and generation metrics per direction | `run_handoff_eval.py eval` |
| `handoff_hellaswag_full.json` | HellaSwag accuracy | `run_handoff_eval.py hellaswag` |
| `handoff_latency_full.json` | stage timings and prefill baselines, 512–4096 tokens | `run_handoff_eval.py handoff` |
| `handoff_*_parts.json` | per-document rows behind the three above | same |
| `handoff_similarity_<dataset>_full.json` | embedding similarity of generated text | `score_similarity.py` |
| `within_family_{fit,standalone,transfer}.json` | Qwen3-8B → Qwen3-32B reproduction | `modal/app.py::main` |
| `cross_family_eval.json` | dev evaluation with truncated source caches; superseded by `handoff_eval_*` | `run_cross_family.py eval` |
| `frozen_test_eval.json` | first test evaluation, same truncation; superseded by `handoff_eval_fineweb_test_cut_full.json` | `run_frozen_eval.py` |
| `residual_mlp_band_{fit,eval,eval_parts}.json` | residual MLP on receiver layers 8–15 | `run_residual_mlp.py --experiment band_8_15` |
| `frozen_candidate.json` | hashes of the two published maps | signed once, before the test evaluation |
| `injection_oracle.json`, `rope_roundtrip.json` | injection and RoPE accuracy | `modal/app.py::main --cmd injection-oracle` |
| `tokenizer_boundary_stats*.json` | token-boundary statistics | `tokenizer_boundary_stats.py` |
| `reproduce_qwen3_8b_to_32b.json` | signed inputs of the within-family run | `kvport.reproduce` |
| `data_splits.json` | document ids and hashes per split | `kvport freeze-splits` |
| `geometry.json`, `bpe_retokenization.json`, `env.json` | model geometry, retokenization rate, GPU environment | setup checks |

Datasets: `fineweb_dev_cut` and `fineweb_test_cut` score one token on the dev and test splits, `fineweb_dev` and `wikitext2` score
continuations, and `stress` uses constructed prompts.

## Other directories

| Directory | Contents | Regenerate with |
|---|---|---|
| `tables/` | every table as Markdown and LaTeX | `uv run python scripts/build_paper_tables.py` |
| `figures/` | supplementary figure of recovery against prefix length | same |
| `samples/` | text generated from each cache, next to the real text | `uv run python scripts/render_samples.py <parts file> <output.md>` |
| `reports/` | decision reports written by pipeline stages; not tracked | the stage itself |

See [docs/reproducibility.md](../docs/reproducibility.md) for full commands and
[docs/evaluation.md](../docs/evaluation.md) for metric definitions.
