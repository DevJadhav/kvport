**Cumulative recovery over the first h tokens of the native greedy continuation (FineWeb-Edu dev)**

| Direction | h | native | KVPort | cold | recovery (matched) | recovery (stored) |
|---|---|---|---|---|---|---|
| Qwen→Llama | 16 | 0.88 | 1.21 | 3.11 | 0.85 [0.83, 0.87] | 0.48 [0.41, 0.55] |
| Qwen→Llama | 32 | 0.85 | 1.18 | 2.36 | 0.78 [0.75, 0.81] | 0.47 [0.41, 0.53] |
| Qwen→Llama | 64 | 0.78 | 1.09 | 1.77 | 0.68 [0.65, 0.72] | 0.43 [0.38, 0.48] |
| Qwen→Llama | 128 | 0.66 | 0.93 | 1.26 | 0.55 [0.50, 0.60] | 0.33 [0.27, 0.39] |
| Qwen→Llama | 256 | 0.44 | 0.66 | 0.80 | 0.39 [0.30, 0.47] | 0.20 [0.10, 0.28] |
| Llama→Qwen | 16 | 0.91 | 1.82 | 3.17 | 0.60 [0.52, 0.67] | 0.60 [0.52, 0.67] |
| Llama→Qwen | 32 | 0.87 | 1.70 | 2.40 | 0.46 [0.37, 0.54] | 0.46 [0.36, 0.54] |
| Llama→Qwen | 64 | 0.78 | 1.53 | 1.71 | 0.19 [0.03, 0.32] | 0.19 [0.03, 0.32] |
| Llama→Qwen | 128 | 0.60 | 1.25 | 1.12 | -0.26 [-0.58, -0.02] | -0.26 [-0.59, -0.01] |
| Llama→Qwen | 256 | 0.38 | 0.87 | 0.65 | -0.77 [-1.39, -0.30] | -0.77 [-1.39, -0.30] |

Cumulative over the horizon, pooled over documents.
