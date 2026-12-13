**Cumulative recovery over the first h tokens of the native greedy continuation (WikiText-2)**

| Direction | h | native | KVPort | cold | recovery (matched) | recovery (stored) |
|---|---|---|---|---|---|---|
| Qwen→Llama | 16 | 0.83 | 1.79 | 3.88 | 0.68 [0.65, 0.72] | 0.36 [0.32, 0.40] |
| Qwen→Llama | 32 | 0.84 | 1.68 | 2.98 | 0.60 [0.57, 0.63] | 0.32 [0.29, 0.36] |
| Qwen→Llama | 64 | 0.76 | 1.47 | 2.17 | 0.49 [0.47, 0.52] | 0.26 [0.23, 0.30] |
| Qwen→Llama | 128 | 0.61 | 1.15 | 1.48 | 0.38 [0.35, 0.42] | 0.19 [0.16, 0.22] |
| Llama→Qwen | 16 | 0.83 | 2.56 | 3.69 | 0.40 [0.33, 0.45] | 0.40 [0.34, 0.45] |
| Llama→Qwen | 32 | 0.82 | 2.54 | 2.83 | 0.14 [0.06, 0.22] | 0.14 [0.06, 0.23] |
| Llama→Qwen | 64 | 0.75 | 2.24 | 2.03 | -0.17 [-0.28, -0.06] | -0.17 [-0.28, -0.06] |
| Llama→Qwen | 128 | 0.63 | 1.80 | 1.48 | -0.38 [-0.56, -0.22] | -0.38 [-0.56, -0.22] |

Cumulative over the horizon, pooled over documents.
