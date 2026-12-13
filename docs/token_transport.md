# Token transport

Two tokenizers split the same text differently, so token *i* of the source and token *i* of the receiver cover
different bytes. Transport decides which source token supplies the KV state of each receiver token.

## Definitions

- Source token *i* covers the half-open UTF-8 byte range `[a_i, b_i)`.
- Receiver token *j* covers `[c_j, d_j)`.
- Special tokens (BOS, EOS, padding) have the span `(-1, -1)` and never match text.

Transport returns a `SparseOperator`: a COO matrix of shape `[T_receiver, T_source]` plus the list of receiver
rows with no source. Keys always come from one source row, because averaging would change their norm.

## Policies

`get_transport(mode)` returns a policy; with no mode it returns `endpoint`. `none` is built by
`kvport.data.gathers.none_operator` for the fitting grid and is not a `get_transport` mode.

| Mode | Rule | Fitted and evaluated? |
|---|---|---|
| `endpoint` (default) | `i*(j) = max { i : b_i ≤ d_j }` | yes, used for all headline results |
| `index_aligned` | `i = j`, up to the shorter sequence; skips receiver specials | fit R² only |
| `none` | copy by row index, specials included | fit R² only |
| `strict_prefix` | `i*(j) = max { i : b_i ≤ c_j }`; lags one token | no, implementation and unit tests only |
| `overlap` | sources with `b_i ≤ d_j` weighted by shared bytes; V is averaged, K takes the largest weight | no, implementation and unit tests only |
| `replicate` | `i = min(j, T_s − 1)` | no |

For a receiver without special tokens, such as Qwen3, `index_aligned` and `none` are the same rule, so their
results toward Qwen are identical.

Validation R² of the Qwen→Llama map at k = 12, mean over receiver layers:

| Transport | Keys | Values |
|---|---|---|
| `endpoint` | 0.650 | 0.419 |
| `index_aligned` | 0.121 | 0.040 |
| `none` | 0.085 | 0.047 |

## Causality

Under `endpoint`, a receiver row never reads a source token that ends after its own last byte. Given fixed
token grids, appending text does not change earlier rows. Two limits apply:

- Byte spans are derived from character offsets. When several tokens share one multi-byte character they get
  the same span, so causality holds per code point and not per byte.
- Appending text can change how a tokenizer splits the tail of the prompt. `prefix_retokenization_rate`
  measures how often.

The operator is built with two pointers in `O(T_s + T_t)`.

## Rows without a source

A receiver row has no eligible source when no source token has ended yet, usually at position 0.
`apply_transport` applies `apply_empty_row_policy`: a receiver BOS row is left for the BOS splice, a source BOS is
marked as the fill when the source has one, and any other content row raises `PolicyError("NO_SOURCE")`. The
fitting and evaluation path calls `gather_kv` directly, which leaves such rows at zero.

## Boundary labels

`label_pairs` gives each receiver token one label, in this order of priority:

| Label | Meaning |
|---|---|
| `special` | the receiver token is a special token |
| `crossing` | spans overlap but neither contains the other |
| `merged` | two or more source tokens lie inside the receiver token |
| `split` | the receiver token lies inside one source token |
| `exact_1to1` | a source token has the same span |

It also sets independent flags: `digit_run`, `multibyte`, `whitespace`, `punct_code`.

### Worked example

```text
text      "id=12345"
source    "id=" [0,3)   "12345" [3,8)
receiver  "id=" [0,3)   "12" [3,5)   "345" [5,8)

endpoint  [0, 0, 1]     "12" reuses "id=" because "12345" has not ended at byte 5
labels    exact_1to1, split, split
```

## Source coverage

The source cache must reach the receiver prefix's last byte. If it stops earlier, every later receiver row repeats
the final source token. Cutting both caches at the same *token count* causes this: a 1022-token Llama prefix
averages 1043 Qwen tokens. Cut the source by byte offset with `source_prefix_count(spans, cut_byte)`, and use
`uncovered_tail` to report any gap.

The effect is large. With both caches cropped to 1024 tokens, Qwen→Llama test recovery is 0.32; with full coverage
it is 0.96. The calibration captures used for fitting were cropped, so 1.8% of their Qwen→Llama rows repeat an
earlier source token. The maps were not refitted.

## Boundary diagnostics

[`scripts/tokenizer_boundary_stats.py`](../scripts/tokenizer_boundary_stats.py) runs on CPU with the pinned
tokenizers; Llama-3.1 needs a Hugging Face token. On 100 FineWeb-Edu dev documents:

| Direction | rows ending on a source boundary | largest lag | rows repeating a source token |
|---|---|---|---|
| Qwen→Llama | 99.998% | 3 bytes | 0.02% |
| Llama→Qwen | 97.97% | 5 bytes | 2.04% |

Digits account for most repeats toward Qwen: Llama groups up to three digits per token and Qwen splits every
digit. On synthetic digit prompts 65% of Qwen rows repeat the previous Llama token, and transfer toward Qwen scores
below no cache at all ([`stress.md`](../artifacts/tables/stress.md)).
