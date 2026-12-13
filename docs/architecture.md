# Architecture

KVPort moves a key-value (KV) cache from a source model to a receiver model so the receiver can
decode without a prefill over the prompt.

```text
source cache ─ strip source RoPE ─ transport to receiver tokens ─ ridge map ─ apply receiver RoPE ─ inject
   (GPU)            (K only)             (K and V)                 (K and V)        (K only)     + 1 token
```

| Step | Module |
|---|---|
| Capture, tokenization, rotary tables | `kvport.model_io` |
| Cache format and validation | `kvport.cache_contract` |
| Byte spans and token alignment | `kvport.transport` ([token_transport.md](token_transport.md)) |
| Rotary strip and re-apply | `kvport.rope` |
| Learned maps | `kvport.mappers` ([mappers.md](mappers.md)) |
| Cache assembly, BOS splice, bootstrap | `kvport.inject` |
| Metrics and reports | `kvport.metrics`, `kvport.evaluation` ([evaluation.md](evaluation.md)) |
| GPU stages used for the paper | `kvport.cloud`, started from `modal/app.py` and `scripts/` |

## Cache contract

`CanonicalCache` (`src/kvport/types.py`) is the only cache type passed between stages. The contract is
versioned as `v0.1` in [`specs/cache_abi_v0.1.yaml`](../specs/cache_abi_v0.1.yaml); the on-disk manifest is
checked against [`specs/cache_contract.schema.json`](../specs/cache_contract.schema.json).

| Field | Contract |
|---|---|
| `kv` | `[L, 2, B, H_kv, T, D]`; role axis 0 = K, 1 = V; each layer is `[B, H, T, D]` |
| dtype | `bfloat16` on disk. `validate_cache` also accepts `float32` in memory |
| `rope_applied` | true while keys still carry a rotation |
| `grid` | `TokenGrid`: ids, half-open UTF-8 byte spans, special mask, positions, tokenizer revision. Specials have span `(-1, -1)` |
| `capture_point` | `post_qk_norm_post_rope` for Qwen3, `post_rope` for Llama and Ministral |
| `model_revision` | pinned commit of the model that produced the cache |
| `manifest_hash` | SHA-256 of the `.safetensors` file |

`write_cache` validates a cache, then writes `<path>.safetensors` and `<path>.json`. `read_cache` checks the
manifest schema and the checksum, then validates the tensors: shape, role axis, dtype, finite values, and
agreement between `T` and the token grid.

## Model adapters

`HuggingFaceAdapter` (`src/kvport/model_io/base.py`) wraps a pinned checkpoint and exposes `tokenize`,
`capture`, `rotary_cos_sin` and `bootstrap`. Every model is described by a file in `configs/model/`.
Loading checks the checkpoint against that file: layer count, KV heads, head dimension, hidden size, RoPE
base, rope scaling, BOS behavior and QK-norm. Revisions must be commit hashes.

| Config | Layers | KV heads × dim | RoPE | QK-norm | BOS |
|---|---|---|---|---|---|
| `llama31_8b` | 32 | 8 × 128 | θ = 5·10⁵, `llama3` scaling | no | yes |
| `qwen3_8b_base`, `qwen3_8b` | 36 | 8 × 128 | θ = 10⁶, unscaled | yes | no |
| `qwen3_32b` | 64 | 8 × 128 | θ = 10⁶, unscaled | yes | no |
| `ministral3_8b` | 34 | 8 × 128 | θ = 10⁶, `yarn` scaling | no | yes |

The Ministral adapter checks conventions only. No maps were fitted and no transfer result is reported for it.

`capture` rejects right-padded batches and runs a batch one row at a time, because batched `bfloat16`
matrix products do not reproduce single-row values within tolerance. `ToyAdapter` is a small random
transformer with a byte-level tokenizer; the CPU tests and the README example use it.

## RoPE strip and re-apply

A cached key at position *p* is `k = R_s(p) k̄`. The receiver assigns the token a different position and uses
a different frequency schedule, so KVPort removes the source rotation before the map and applies the
receiver's afterwards:

```text
k_r = R_r(p') (W_K R_s(p)ᵀ k_s + b_K)        p' = position in the receiver's token grid
v_r = W_V v_s + b_V
```

- Values are never rotated. `strip_rope` and `apply_rope` raise an error for any role other than K.
- Cos/sin tables come from each checkpoint's own rotary module, so scaling rules are not re-implemented.
- Rotations run in `float32` and are cast to `bfloat16` once, when the cache is stored.

Both parts of the correction matter. Next-token recovery on the test split, changing only the rotation
applied after the map:

| Rotation applied to mapped keys | Qwen→Llama | Llama→Qwen |
|---|---|---|
| receiver schedule, receiver position (KVPort) | 0.96 | 0.83 |
| receiver schedule, source token index | 0.36 | 0.39 |
| source schedule, receiver position | 0.36 | 0.05 |
| none | 0.16 | −0.31 |

Source: [`artifacts/tables/attribution_test_cut.md`](../artifacts/tables/attribution_test_cut.md).

## Injection

For a prompt of *m* receiver tokens the transplanted cache covers tokens `0..m-2`, and the receiver runs one
forward pass on token `m-1` (`kvport.inject.bootstrap`). That pass produces the first logits. `bootstrap` raises
an error if the adapter used any number of forward passes other than one.

- The source cache must reach the last byte of the receiver prefix. `source_prefix_count`
  (`kvport.transport.coverage`) returns how many source tokens end by a given byte.
- A receiver BOS token has no source counterpart. `assemble_mapped` and `splice_bos` can insert the receiver's
  own BOS row. The published handoff instead keeps the mapped output for that row; using the native row gives
  the same test recovery (0.96) toward Llama.
- `to_past_key_values_for_model` converts the cache to a Hugging Face `DynamicCache` and places each layer on
  its own device.

To check injection without a learned map, each model's own prefix cache is injected and compared with an
ordinary prefill on 1000 prompts ([`injection_oracle.json`](../artifacts/manifests/injection_oracle.json)):

| Model | max abs. logit difference, fp32 | mean KL, bf16 | top-1 agreement, bf16 |
|---|---|---|---|
| Qwen3-8B-Base | 4.9e-5 | 1.9e-3 | 0.942 |
| Llama-3.1-8B | 1.8e-5 | 3.6e-4 | 0.973 |

Accepted limits are 1e-3, 5e-3 and 0.90 ([`specs/numerics.yaml`](../specs/numerics.yaml)). The `bfloat16`
limits were relaxed during the project because prefill and decode already disagree that much in plain Hugging
Face code; the amendments are recorded in [`specs/hypotheses.yaml`](../specs/hypotheses.yaml).
