**Teacher-forced NLL by token window after the handoff, scored on real document text (WikiText-2)**

| Direction | tokens | n | native | KVPort | cold | recovery | ΔNLL vs native | worse than cold | recovery (stored) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen→Llama | 1-1 | 100 | 2.00 | 3.07 | 7.33 | 0.80 [0.72, 0.88] | 1.07 [0.64, 1.55] | 0.08 | 0.20 |
| Qwen→Llama | 2-16 | 100 | 1.74 | 2.71 | 4.40 | 0.64 [0.60, 0.68] | 0.96 [0.82, 1.13] | 0.00 | 0.35 |
| Qwen→Llama | 17-32 | 100 | 1.83 | 2.52 | 3.00 | 0.41 [0.35, 0.46] | 0.69 [0.58, 0.82] | 0.12 | 0.23 |
| Qwen→Llama | 33-64 | 100 | 1.72 | 2.26 | 2.44 | 0.25 [0.19, 0.30] | 0.54 [0.47, 0.62] | 0.23 | 0.12 |
| Qwen→Llama | 65-128 | 100 | 1.78 | 2.26 | 2.28 | 0.04 [-0.01, 0.09] | 0.48 [0.43, 0.55] | 0.47 | -0.03 |
| Llama→Qwen | 1-1 | 100 | 1.75 | 3.03 | 7.78 | 0.79 [0.72, 0.86] | 1.28 [0.82, 1.77] | 0.09 | 0.79 |
| Llama→Qwen | 2-16 | 100 | 1.90 | 3.95 | 4.29 | 0.14 [0.05, 0.22] | 2.06 [1.85, 2.26] | 0.36 | 0.14 |
| Llama→Qwen | 17-32 | 100 | 1.87 | 4.08 | 2.89 | -1.17 [-1.55, -0.88] | 2.21 [2.01, 2.42] | 0.84 | -1.17 |
| Llama→Qwen | 33-64 | 100 | 1.83 | 3.78 | 2.53 | -1.79 [-2.23, -1.41] | 1.95 [1.79, 2.12] | 0.98 | -1.79 |
| Llama→Qwen | 65-128 | 100 | 1.82 | 3.39 | 2.27 | -2.52 [-3.08, -2.06] | 1.57 [1.45, 1.70] | 0.98 | -2.52 |

Windows are disjoint; window 1 is the one-token probe. KVPort uses matched source coverage; the last column is the stored-capture geometry.
