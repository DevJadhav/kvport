**Recovery on real text when one part of the transplant is replaced (FineWeb-Edu dev, one-token probe)**

| cache | Qwen→Llama 1-1 | Llama→Qwen 1-1 |
|---|---|---|
| native K, native V | 1.00 | 1.00 |
| mapped K, native V | 0.93 | 0.97 |
| native K, mapped V | 0.97 | 0.68 |
| mapped K, mapped V | 0.92 | 0.80 |
| mapped, native BOS row | 0.92 | – |
| RoPE at source index | 0.37 | 0.32 |
| RoPE with source schedule | 0.44 | -0.07 |
| no RoPE re-application | 0.22 | -0.33 |

Columns are token windows after the handoff. Rows 1–4 are the K/V 2×2; the last three ablate the RoPE correction on the full transplant.
