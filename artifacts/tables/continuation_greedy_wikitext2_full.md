**Teacher-forced NLL by token window after the handoff, scored on native greedy text (WikiText-2)**

| Direction | tokens | n | native | KVPort | cold | recovery | ΔNLL vs native | worse than cold | recovery (stored) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen→Llama | 1-1 | 100 | 0.72 | 1.78 | 6.62 | 0.82 [0.74, 0.89] | 1.07 [0.67, 1.53] | 0.02 | 0.21 |
| Qwen→Llama | 2-16 | 100 | 0.83 | 1.79 | 3.70 | 0.67 [0.63, 0.70] | 0.96 [0.82, 1.11] | 0.00 | 0.38 |
| Qwen→Llama | 17-32 | 100 | 0.84 | 1.57 | 2.07 | 0.40 [0.35, 0.46] | 0.73 [0.60, 0.87] | 0.08 | 0.23 |
| Qwen→Llama | 33-64 | 100 | 0.69 | 1.26 | 1.37 | 0.15 [0.10, 0.20] | 0.58 [0.48, 0.69] | 0.34 | 0.08 |
| Qwen→Llama | 65-128 | 100 | 0.46 | 0.82 | 0.79 | -0.09 [-0.22, -0.00] | 0.36 [0.28, 0.45] | 0.64 | -0.14 |
| Llama→Qwen | 1-1 | 100 | 0.64 | 2.23 | 6.96 | 0.75 [0.68, 0.81] | 1.59 [1.20, 2.05] | 0.06 | 0.75 |
| Llama→Qwen | 2-16 | 100 | 0.84 | 2.58 | 3.48 | 0.34 [0.27, 0.41] | 1.74 [1.55, 1.95] | 0.18 | 0.34 |
| Llama→Qwen | 17-32 | 100 | 0.81 | 2.53 | 1.96 | -0.49 [-0.73, -0.28] | 1.71 [1.51, 1.93] | 0.69 | -0.49 |
| Llama→Qwen | 33-64 | 100 | 0.69 | 1.94 | 1.23 | -1.34 [-1.87, -0.91] | 1.26 [1.11, 1.42] | 0.85 | -1.34 |
| Llama→Qwen | 65-128 | 100 | 0.51 | 1.36 | 0.94 | -1.01 [-1.67, -0.56] | 0.85 [0.69, 1.01] | 0.82 | -1.01 |

Windows are disjoint; window 1 is the one-token probe. KVPort uses matched source coverage; the last column is the stored-capture geometry.
