# Evaluation

Each cache-transfer condition is compared with two references: the receiver's own prefill and the receiver without the
prompt. Definitions below match the code in `src/kvport/metrics/` and `src/kvport/cloud/handoff_eval.py`.

## Conditions

| Condition | Cache given to the receiver | Name in result files |
|---|---|---|
| native prefill | its own cache over the whole prefix | `native`, `nll_ceil`, "ceiling" |
| KVPort | mapped source cache for the prefix, plus one token run by the receiver | `kvport`, `nll_cand` |
| cold | nothing; only the tokens after the prefix | `cold`, `nll_floor`, "floor" |
| self-cache | its own cache, passed through strip, re-apply and injection | `selfcache` |
| same-family control | a ridge map fitted from a model to itself | `control_directions` |

Ablations replace one part of the transfer: `k_only` and `v_only` map one role and keep the other native;
`rope_srcpos`, `rope_srcfreq` and `rope_none` change the rotation; `bos_native` uses the receiver's own BOS row.

## Metrics

### Negative log-likelihood and perplexity

```text
NLL = −log p(next token)         mean over scored tokens, in nats (lower is better)
PPL = exp(mean NLL)
```

Cross-family scores transplant a 1022-token prefix. The receiver processes one more token and is scored on the next
one, or on the following tokens in fixed windows (`1`, `2–16`, `17–32`, `33–64`, `65–128`, `129–256`).

Prefix perplexity, used within a family, scores tokens 1025–2048 of 2048-token WikiText-2 chunks given the first 1024.
Results are ratios of transfer PPL to native PPL; 1.0 matches native prefill.

### Recovery

The share of the gap between no context and native prefill that the transferred cache closes:

```text
recovery = (NLL_cold − NLL_kvport) / (NLL_cold − NLL_native)
```

0 equals no context, 1 equals native prefill, and negative values are worse than no context. Recovery is never clipped.

Headline numbers are **pooled**: means are taken over documents first, then the ratio. This differs from the mean of
per-document ratios, which a few documents with a near-zero gap can dominate. For Qwen→Llama on the test split the pooled
value is 0.96, the median ratio 0.99 and the mean ratio 0.02. `kvport.metrics.stats.recovery` returns per-document ratios and
drops documents with a gap under 1e-3 nats, so its `mean` is not the headline statistic. `cross_family_eval.json` reports that
mean of ratios (0.348 and 0.753), and `frozen_test_eval.json` reports both.

Recovery becomes hard to read when the cold baseline catches up, because the denominator shrinks. For multi-token results,
use excess NLL.

### NLL gaps

| Quantity | Definition |
|---|---|
| excess NLL | `NLL_kvport − NLL_native` |
| `kl_reduction` | `NLL_cold − NLL_kvport`; positive means the cache helps. Only the lower confidence bound is stored |
| `kl_gap` | `NLL_cold − NLL_native`, the available gap |

The last two names are historical. They are differences in NLL, not KL divergences. Actual KL divergence,
`KL(p_native ‖ p_candidate)` in `float32`, is computed by `kvport.metrics.distribution.dist_metrics` together with
Jensen-Shannon divergence and top-1 and top-5 agreement; the injection check uses it.

### Map fit

`R² = 1 − RSS/TSS` per receiver layer, head and role on held-out documents, against the evaluation-set mean. Values can be
negative. Per-layer matrices are in `bundles/r2_diagnostics/`.

### Generation

- **Teacher-forced windows**: NLL on the document's real continuation, or on the native greedy text.
- **Free-running similarity**: cosine similarity of BAAI/bge-m3 embeddings between a cache's greedy text and the real continuation.
- **Matching prefix**: number of greedy tokens equal to native prefill's before the first difference.

### HellaSwag

Accuracy of length-normalized continuation scoring (`acc_norm`). The cache holds the context except its last token.
**Retention** is KVPort accuracy divided by native accuracy.

### Latency

Time to first token (TTFT) is the sum of six timed stages: strip, transport, map, RoPE, inject, bootstrap. The baseline is a
measured receiver prefill of the same tokens with SDPA attention and last-position logits. Results assume that the source cache
already exists on the GPU. If the source must prefill first, that time has to be added.

`scripts/run_systems_benchmark.py` reports an older figure extrapolated from about 1022 to 2048 tokens. Use
`handoff_latency_full.json` instead.

## Results

Next token, 1022-token prefix, k = 12, endpoint transport. Intervals are 95% document bootstraps.

| Direction | Split | n | Cold | KVPort | Prefill | Recovery |
|---|---|---|---|---|---|---|
| Qwen→Llama | test | 256 | 6.64 | 2.15 | 1.99 | 0.96 [0.94, 0.98] |
| Llama→Qwen | test | 256 | 6.34 | 2.59 | 1.82 | 0.83 [0.79, 0.87] |
| Qwen→Llama | dev | 100 | 6.83 | 2.35 | 1.97 | 0.92 [0.86, 0.97] |
| Llama→Qwen | dev | 100 | 6.17 | 2.70 | 1.84 | 0.80 [0.73, 0.88] |

Excess NLL on the real continuation (FineWeb-Edu dev, nats per token):

| Tokens after handoff | 1 | 2–16 | 17–32 | 33–64 | 65–128 | 129–256 |
|---|---|---|---|---|---|---|
| Qwen→Llama | 0.37 | 0.30 | 0.26 | 0.25 | 0.23 | 0.26 |
| Llama→Qwen | 0.83 | 0.95 | 1.03 | 1.02 | 0.94 | 0.90 |

The excess does not grow, but the cold receiver builds its own context as it reads the continuation. It matches or beats KVPort
from about token 65–128 toward Llama and 17–32 toward Qwen.

| HellaSwag, n = 1000 | Native | KVPort | No context | Retention |
|---|---|---|---|---|
| Qwen→Llama | 66.9% | 60.0% | 41.3% | 90% |
| Llama→Qwen | 66.1% | 55.8% | 39.6% | 84% |

| TTFT speedup by prompt tokens | 512 | 1024 | 1536 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|---|
| Qwen→Llama | 0.71× | 0.86× | 1.14× | 1.28× | 1.54× | 1.70× |
| Llama→Qwen | 0.68× | 0.79× | 1.03× | 1.16× | 1.44× | 1.65× |

Every table, with intervals, is in [`artifacts/tables/`](../artifacts/tables/).

## Datasets and splits

| Dataset | Use | Config |
|---|---|---|
| FineWeb-Edu `sample-10BT` | calibration and main evaluation | `configs/data/fineweb_edu.yaml`, `cross_family.yaml` |
| WikiText-2 | prefix perplexity; out-of-domain evaluation | `configs/data/wikitext2.yaml` |
| HellaSwag | task accuracy: 1000 items across families, 2000 within | `configs/data/hellaswag.yaml` |
| constructed prompts | digits, code, multilingual text, whitespace, tokenizer boundaries | `configs/data/stress.yaml` |

FineWeb-Edu documents are split into 500 train, 100 selection, 100 dev and 256 test. The audit split is the last 50 train
documents. Splits come from seed 20260825 and their hashes are in
[`data_splits.json`](../artifacts/manifests/data_splits.json).

Code paths that fit or select maps refuse the test split, and evaluating it requires a signed candidate with matching bundle
hashes. The test split was scored twice: once with truncated source caches and once after fixing the truncation. Llama→Qwen, which
the error did not affect, gave the same recovery both times.

## Statistics

- Paired bootstrap over documents, 95% intervals, fixed seed.
- `kvport.metrics.stats` also provides the Wilcoxon signed-rank test, the paired t-test and Holm correction.
- Trend fits with fewer than six directions raise an error.

## Determinism

`set_determinism` fixes seeds, disables TF32, sets `CUBLAS_WORKSPACE_CONFIG` and selects the math SDPA backend. Tolerances are in
[`specs/numerics.yaml`](../specs/numerics.yaml). In `bfloat16`, prefill and cached decode of the same model already differ: native
prefill fed its own greedy output disagrees with it after a median of 69 (Llama) and 36 (Qwen) tokens.

## Limits of the evidence

- One cross-family pair, with equal KV head count and size.
- Maps fitted on one domain. WikiText-2 next-token recovery is 0.80 and 0.79.
- On synthetic prompts, recovery is 0.61 toward Llama and 0.13 toward Qwen; Qwen does worse than no cache on digits.
- Greedy decoding up to 256 tokens and one multiple-choice task.
- `cross_family_eval.json`, `frozen_test_eval.json` and the `residual_mlp_band_*` files use the truncated source cache. The
  `handoff_*` files supersede the first two.
