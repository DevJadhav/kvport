**Recovery on real text when one part of the transplant is replaced (WikiText-2)**

| cache | Qwen→Llama 1-1 | Qwen→Llama 2-16 | Qwen→Llama 17-32 | Llama→Qwen 1-1 | Llama→Qwen 2-16 | Llama→Qwen 17-32 |
|---|---|---|---|---|---|---|
| native K, native V | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| mapped K, native V | 0.91 | 0.27 | -0.77 | 0.94 | 0.62 | -0.16 |
| native K, mapped V | 0.87 | 0.81 | 0.71 | 0.19 | -1.02 | -3.98 |
| mapped K, mapped V | 0.80 | 0.64 | 0.41 | 0.79 | 0.14 | -1.17 |
| mapped, native BOS row | 0.80 | 0.64 | 0.41 | – | – | – |
| RoPE at source index | 0.29 | 0.09 | -0.41 | -0.20 | -0.31 | -1.40 |
| RoPE with source schedule | 0.40 | 0.41 | 0.23 | -0.06 | -0.39 | -1.47 |
| no RoPE re-application | 0.10 | 0.30 | 0.20 | -0.37 | -0.56 | -1.48 |

Columns are token windows after the handoff. Rows 1–4 are the K/V 2×2; the last three ablate the RoPE correction on the full transplant.
