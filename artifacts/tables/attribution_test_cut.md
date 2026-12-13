**Recovery on real text when one part of the transplant is replaced (FineWeb-Edu test, one-token probe)**

| cache | Qwen→Llama 1-1 | Llama→Qwen 1-1 |
|---|---|---|
| native K, native V | 1.00 | 1.00 |
| mapped K, native V | 0.94 | 0.97 |
| native K, mapped V | 0.97 | 0.79 |
| mapped K, mapped V | 0.96 | 0.83 |
| mapped, native BOS row | 0.96 | – |
| RoPE at source index | 0.36 | 0.39 |
| RoPE with source schedule | 0.36 | 0.05 |
| no RoPE re-application | 0.16 | -0.31 |

Columns are token windows after the handoff. Rows 1–4 are the K/V 2×2; the last three ablate the RoPE correction on the full transplant.
