# Reproducibility

There are three levels. Most checks need no GPU.

| Level | Needs | Covers |
|---|---|---|
| CPU checks | Python 3.12 | library behavior, numerics on toy models, cache contract |
| Tables and figures | the files in this repository | every table and generated figure, from stored results |
| Full pipeline | Modal account, Hugging Face access to Llama-3.1 | captures, map fitting, GPU evaluation |

The GPU pipeline was last run before the scripts and Modal functions were renamed for this release. The CPU tests and table
generation were checked after the rename; the GPU stages were not.

## CPU checks

```bash
uv sync --extra dev
uv run bash release/reproduce.sh
uv run pytest -m cpu
```

`release/reproduce.sh` injects a toy model's cache and compares the logits with an ordinary prefill, then checks the repository
layout.

## Calibration data

```bash
cd release/calib && shasum -a 256 -c SHA256SUMS
```

The expected result is `calibration_texts.jsonl: OK`. The file holds the texts of the within-family
fit. The cross-family texts are rebuilt from the pinned dataset revision; [`release/README.md`](../release/README.md) describes both.

## Tables and figures

```bash
uv run python scripts/build_paper_tables.py
```

This reads `artifacts/manifests/` and writes `artifacts/tables/`, `artifacts/figures/`, and the latency and multi-token figures in
`paper/figures/`. On an unmodified checkout `git status` stays clean.

```bash
uv run python scripts/plot_transport_figure.py
```

This redraws the transport figure with the real tokenizers, so it needs access to the Llama-3.1 tokenizer. `fig_pipeline.tex` is drawn
by hand. Build the paper with any LaTeX distribution, for example Tectonic:

```bash
cd paper && tectonic main.tex
```

## Full pipeline on Modal

Modal is an optional backend for the paper's GPU runs. The library does not depend on it.

### Hardware

| Stage | GPU |
|---|---|
| Within-family maps and evaluation (Qwen3-32B) | 2 × A100-80GB for the 32B model |
| Cross-family capture, fit, evaluation | 1 × A100-80GB per container, up to 10 containers |
| Latency | 1 × H100 per direction |

The image pins Python 3.12, torch 2.6.0, transformers 4.51.3 and CUDA 12.4. `kvport check-resources` prints the GPU budget per
stage from `specs/modal_resources.yaml`; no stage may exceed 10 GPUs.

### Setup

1. Accept the [Llama 3.1 license](https://huggingface.co/meta-llama/Llama-3.1-8B) and create a Hugging Face token.
2. Set `HF_TOKEN` in `.env`, or create a Modal secret named `huggingface-secret` that holds it.
3. Install, create the weights volume, and deploy:

```bash
uv sync --extra dev --extra cloud --extra analysis
uv run modal volume create kvport-weights
PYTHONPATH=./src uv run modal deploy modal/app.py
```

The scripts call deployed functions, so deploy again after any code change. `artifacts/reports/` is copied into the image at deploy
time.

### Stages

Run them in this order. Each writes a summary to `artifacts/manifests/`.

| # | Stage | Command |
|---|---|---|
| 1 | Cache injection check | `uv run modal run modal/app.py::main --cmd injection-oracle --n-prompts 1000` |
| 2 | Ridge checks | `uv run modal run modal/app.py::main --cmd ridge-checks` |
| 3 | Within-family capture | `uv run modal run modal/app.py::main --cmd within-family-capture-8b`, then `within-family-capture-32b` |
| 4 | Within-family fit | `uv run modal run modal/app.py::main --cmd within-family-fit` |
| 5 | Within-family evaluation | `uv run modal run modal/app.py::main --cmd within-family-standalone`, then `within-family-transfer`, then `uv run python scripts/run_within_family.py decide` |
| 6 | Cross-family capture | deploy again, then `uv run python scripts/run_capture.py launch`, `wait`, `finalize` |
| 7 | Cross-family fit and evaluation | `uv run python scripts/run_cross_family.py all` |
| 8 | Residual MLP (optional) | `uv run python scripts/run_residual_mlp.py all --experiment band_8_15` |
| 9 | Handoff evaluation | below |

Capture refuses to start unless the within-family report has status `PASS`. That report is written by `decide` in stage 5, which is
why stage 6 starts with a new deployment.

Stage 9 loads only bundles whose SHA-256 matches
[`frozen_candidate.json`](../artifacts/manifests/frozen_candidate.json). A refit can differ in the last bits. In that case write a
new registry with the hashes of your bundles. `write_registry` refuses to overwrite a signed one, so move the published file away
first.

```bash
uv run python scripts/run_handoff_eval.py prepare
uv run python scripts/run_handoff_eval.py eval --dataset fineweb_dev_cut --n-docs 100 --n-gen 1 --no-free-run
uv run python scripts/run_handoff_eval.py eval --dataset fineweb_dev --n-docs 100 --n-gen 256
uv run python scripts/run_handoff_eval.py eval --dataset wikitext2 --n-docs 100 --n-gen 128
uv run python scripts/run_handoff_eval.py eval --dataset stress --n-docs 100 --n-gen 8 --no-free-run --shards 1
uv run python scripts/run_handoff_eval.py eval --dataset fineweb_test_cut --n-docs 256 --n-gen 1 --no-free-run --shards 1
uv run python scripts/run_handoff_eval.py hellaswag --n-docs 1000
uv run python scripts/run_handoff_eval.py handoff --n-docs 18
uv run python scripts/score_similarity.py artifacts/manifests/handoff_eval_fineweb_dev_full_parts.json
uv run python scripts/score_similarity.py artifacts/manifests/handoff_eval_wikitext2_full_parts.json
uv run python scripts/build_paper_tables.py
```

Start these one at a time. `--smoke` runs a few documents under a separate tag and cannot overwrite full results.
`scripts/modal_budget.py` records spending and refuses a job whose worst case would pass its hard stop of 30 USD. Change
`HARD_STOP_USD` there if you need more.

### Compute used

Handoff stages, seconds inside the function for each container (2026-10-03):

| Run | GPU | Seconds |
|---|---|---|
| One token, dev | A100-80GB | 202 + 231 |
| FineWeb-Edu continuation | A100-80GB | 1685 + 3857 |
| WikiText-2 continuation | A100-80GB | 1692 + 1577 |
| Constructed prompts | A100-80GB | 358 |
| One token, test | A100-80GB | 878 |
| HellaSwag | A100-80GB | 467 + 589 |
| Latency | H100 | 262 + 298 |

With smoke tests and one repeated latency sweep this came to 3.3 A100-80GB hours and 0.4 H100 hours, billed at 11.94 USD. The
within-family fit took about 5.3 hours on one A100-80GB, 4.3 of them in the ridge solve
([`within_family_fit.json`](../artifacts/manifests/within_family_fit.json)). Times for the remaining stages were not recorded in
the repository.

## Running without Modal

Stage code lives in `kvport.cloud` and does not import Modal for computation. Set `KVPORT_FEATURES` to a local directory for captures
and bundles and call a stage function directly, for example `kvport.cloud.handoff_eval.run_handoff_eval_shard`. This path needs a
GPU of the size listed above and is not covered by tests.

## What is not in the repository

- Fitted weights. Manifests in `bundles/` record their hashes. Regenerate them with the pipeline or ask the authors.
- Captured caches.
- Model and dataset files, which are downloaded at pinned revisions from `configs/`.
