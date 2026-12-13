**Recovery on real text when one part of the transplant is replaced (FineWeb-Edu dev)**

| cache | Qwen→Llama 1-1 | Qwen→Llama 2-16 | Qwen→Llama 17-32 | Llama→Qwen 1-1 | Llama→Qwen 2-16 | Llama→Qwen 17-32 |
|---|---|---|---|---|---|---|
| native K, native V | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| mapped K, native V | 0.93 | 0.02 | -1.79 | 0.97 | 0.85 | 0.70 |
| native K, mapped V | 0.97 | 0.93 | 0.90 | 0.68 | 0.29 | -0.66 |
| mapped K, mapped V | 0.92 | 0.82 | 0.64 | 0.81 | 0.45 | -0.34 |
| mapped, native BOS row | 0.93 | 0.82 | 0.66 | – | – | – |
| RoPE at source index | 0.37 | 0.18 | -0.16 | 0.32 | 0.29 | -0.40 |
| RoPE with source schedule | 0.44 | 0.46 | 0.40 | -0.07 | -0.03 | -0.57 |
| no RoPE re-application | 0.22 | 0.32 | 0.31 | -0.33 | -0.17 | -0.67 |

Columns are token windows after the handoff. Rows 1–4 are the K/V 2×2; the last three ablate the RoPE correction on the full transplant.
