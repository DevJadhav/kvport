# KVPort

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/DevJadhav/kvport/actions/workflows/ci.yml/badge.svg)](https://github.com/DevJadhav/kvport/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/kvport_paper.pdf)

When a request moves from one language model to another, the new model normally rebuilds its key-value (KV) cache with a full
prefill over the prompt. KVPort converts the first model's cache into one the second model can decode from, even when the two
models come from different families and use different tokenizers. The receiver runs one token instead of the whole prompt.

This repository holds the library, the evaluation code and the stored results for the paper *KVPort: Zero-Prefill Cross-Family KV
Cache Transfer Across Tokenizers Without Receiver Prefill*.

## How it works

```mermaid
flowchart LR
    A[Source KV cache] --> B[Remove source RoPE<br/>keys only]
    B --> C[Align tokens by<br/>UTF-8 byte spans]
    C --> D[Per-head<br/>ridge map]
    D --> E[Apply receiver RoPE<br/>keys only]
    E --> F[Inject cache and<br/>run one token]
```

1. **Capture.** The source cache is stored in a fixed format with its tokens' byte spans and the model revision.
2. **Remove RoPE.** Source keys are rotated back to position-free content.
3. **Transport.** Each receiver token takes the KV state of the last source token that ends at or before its own last byte. No shared
   vocabulary is needed.
4. **Map.** A ridge regression per receiver head maps keys and values, using 12 source layers chosen by validation R². Maps are
   fitted once, offline, on 500 documents.
5. **Apply RoPE and inject.** Keys get the receiver's rotation at the receiver's positions, and the receiver runs one token.

Details: [architecture](docs/architecture.md), [token transport](docs/token_transport.md), [mappers](docs/mappers.md).

## Results

Qwen3-8B-Base and Llama-3.1-8B, 12 source layers:

| | Qwen→Llama | Llama→Qwen |
|---|---|---|
| Next-token recovery, held-out test (n = 256) | 0.96 [0.94, 0.98] | 0.83 [0.79, 0.87] |
| HellaSwag accuracy: prefill / KVPort / no context (n = 1000) | 66.9 / 60.0 / 41.3% | 66.1 / 55.8 / 39.6% |
| Extra loss per token over 256 tokens | 0.23–0.37 nats | 0.83–1.03 nats |
| Time to first token vs. prefill, 1024 tokens | 0.86× | 0.79× |
| Time to first token vs. prefill, 2048 tokens | 1.28× faster | 1.16× faster |
| Time to first token vs. prefill, 4096 tokens | 1.70× faster | 1.65× faster |

*Recovery* is the share of the loss gap between no context and full prefill that KVPort closes. Latency is measured on an H100 against
SDPA prefill and assumes the source cache is already on the GPU.

Within one family (Qwen3-8B → Qwen3-32B), perplexity is 1.155× native prefill, against 1.175× for the published method this step
reproduces.

**Limits.** Below about 1,500 tokens KVPort is slower than prefill. Only one cross-family pair was tested. Toward Qwen the transferred
cache suits short outputs only: after roughly 16 tokens of given text, a receiver without the prompt predicts as well. Digit-heavy
prompts transfer badly toward Qwen. See [evaluation](docs/evaluation.md).

## Installation

Requires Python 3.12 or later and PyTorch 2.6 or later. The CPU examples and tests need no GPU and no account.

```bash
git clone https://github.com/DevJadhav/kvport.git
cd kvport
uv sync --extra dev
```

Or with pip, in a virtual environment:

```bash
pip install -e ".[dev]"
```

| Extra | Adds |
|---|---|
| `dev` | pytest, ruff, mypy, hypothesis and the reference implementation used in parity tests |
| `cloud` | Modal client, for the GPU pipeline |
| `analysis` | sentence-transformers, for text similarity |
| `eval` | lm-eval |

Llama-3.1 is a gated model. To load it, accept its license on Hugging Face, then copy `.env.example` to `.env` and set `HF_TOKEN`.

Install from a checkout, as shown. The command line and configuration loader read `configs/` and `specs/` from the repository.

## Quickstart

Inspect a pinned model configuration and the GPU budget per pipeline stage:

```bash
uv run kvport model-pins llama31_8b
uv run kvport check-resources
```

Run a check that injects a toy model's cache and compares it with a normal prefill:

```bash
uv run bash release/reproduce.sh
```

Capture, validate and align caches in Python. This runs on a CPU in seconds:

```python
import numpy as np
import torch

from kvport.cache_contract import read_cache, write_cache
from kvport.mappers import RidgeStats, solve_ridge
from kvport.model_io.base import ToyAdapter
from kvport.transport import get_transport

# A small random transformer with a byte-level tokenizer stands in for a real model.
adapter = ToyAdapter(seed=0)
cache = adapter.capture(adapter.tokenize("id=12345"))
write_cache("demo_cache/toy", cache)  # validates, then writes .safetensors and .json
print(read_cache("demo_cache/toy").kv.shape)  # [layers, K/V, batch, heads, tokens, dim]

# Align two tokenizations of "id=12345" by byte span.
source = torch.tensor([[0, 3], [3, 8]])  # "id=", "12345"
receiver = torch.tensor([[0, 3], [3, 5], [5, 8]])  # "id=", "12", "345"
print(get_transport("endpoint").build(source, receiver).row_to_col())  # tensor([0, 0, 1])

# Fit one ridge map on synthetic features.
rng = np.random.default_rng(0)
x = rng.standard_normal((512, 16))
y = x @ rng.standard_normal((16, 4))
stats = RidgeStats.empty(d_in=16, d_out=4)
stats.add(x, y)
print(solve_ridge(stats, lam=0.01).weight.shape)  # (16, 4)
```

Transferring between the real models needs a GPU and fitted maps. The maps are not included here; see
[reproducibility](docs/reproducibility.md) to fit them.

## Reproducing the paper

Regenerate every table and the result figures from the stored results, without a GPU:

```bash
uv run python scripts/build_paper_tables.py
```

The full pipeline captures caches, fits the maps and runs the evaluation on [Modal](https://modal.com). It needs a Modal account and
access to Llama-3.1. [docs/reproducibility.md](docs/reproducibility.md) lists the commands, hardware and cost.

## Repository structure

```text
src/kvport/      library: cache format, transport, RoPE, mappers, injection, metrics
  cloud/         GPU stages of the paper's pipeline
configs/         pinned models, datasets, mappers and evaluation settings
specs/           machine-readable cache contract, tolerances, hypotheses, GPU budgets
scripts/         pipeline drivers, table and figure generation
modal/           optional Modal backend
tests/           CPU, GPU and parity tests
artifacts/       stored results, tables and sample outputs
bundles/         manifests and fit diagnostics of the ridge maps (no weights)
evals/           sealed evaluation fixtures
release/         within-family calibration texts and the CPU smoke check
paper/           LaTeX source, figures and PDF
docs/            documentation
```

## Documentation

| Page | Contents |
|---|---|
| [architecture.md](docs/architecture.md) | cache contract, model adapters, RoPE handling, injection |
| [token_transport.md](docs/token_transport.md) | alignment rules, causality, boundary diagnostics |
| [mappers.md](docs/mappers.md) | ridge and other maps, layer selection, bundle format |
| [evaluation.md](docs/evaluation.md) | metrics, baselines, datasets, full results, limits |
| [reproducibility.md](docs/reproducibility.md) | hardware, commands, calibration check, compute used |
| [CONTRIBUTING.md](CONTRIBUTING.md) | development setup, adding models and mappers |
| [artifacts/README.md](artifacts/README.md) | what each result file contains |
| [bundles/README.md](bundles/README.md) | fit manifests and diagnostics |
| [release/README.md](release/README.md) | calibration data provenance |

## Citation

```bibtex
@inproceedings{chu2026kvport,
  title     = {KVPort: Zero-Prefill Cross-Family KV Cache Transfer Across Tokenizers Without Receiver Prefill},
  author    = {Chu, Lan and Jadhav, Dev and Sokolewicz, Robert Jan},
  booktitle = {NeurIPS 2026 Workshop on SLMs for Agentic Systems},
  address   = {Paris, France},
  year      = {2026}
}
```

<!-- Add the arXiv or OpenReview URL here once the paper has one. -->

## License

The code is licensed under [Apache-2.0](LICENSE). Models and datasets keep their own terms:

| Asset | License |
|---|---|
| Qwen3-8B, Qwen3-8B-Base, Qwen3-32B | Apache-2.0 |
| Llama-3.1-8B | Llama 3.1 Community License |
| FineWeb-Edu, including the calibration texts in `release/calib/` | ODC-By-1.0 |
| HellaSwag | MIT |
| WikiText-2 | CC BY-SA 3.0 |
| BAAI/bge-m3 | MIT |
