**One-token probe at a 1022-token prefix: stored-capture geometry vs matched source coverage**

| Direction | split | n | cold | re-prefill | KVPort stored (NLL) | recovery stored | KVPort matched (NLL) | recovery matched | mean of ratios | median of ratios |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen→Llama | dev | 100 | 6.83 | 1.97 | 5.50 | 0.27 [0.13, 0.41] | 2.35 | 0.92 [0.86, 0.97] | 0.82 | 0.99 |
| Llama→Qwen | dev | 100 | 6.17 | 1.84 | 2.70 | 0.80 [0.72, 0.88] | 2.70 | 0.80 [0.73, 0.88] | 0.76 | 0.90 |
| Qwen→Llama | test | 256 | 6.64 | 1.99 | 5.15 | 0.32 [0.23, 0.41] | 2.15 | 0.96 [0.94, 0.98] | 0.02 | 0.99 |
| Llama→Qwen | test | 256 | 6.34 | 1.82 | 2.59 | 0.83 [0.79, 0.87] | 2.59 | 0.83 [0.79, 0.87] | 0.66 | 0.93 |

NLL in nats. Recovery is pooled (ratio of means) with a 95% document bootstrap. Stored = source cache cropped to 1024 tokens, the earlier evaluation geometry; matched = source cache covers the receiver prefix.
