**Prefix-length sweep split by whether the stored source cache covers the prefix**

| Direction | prefix | docs uncovered (of 100) | recovery, all | recovery, covered docs | recovery, uncovered docs | uncovered docs worse than cold |
|---|---|---|---|---|---|---|
| Qwen→Llama | 32 | 0 | 0.96 | 0.96 | – | – |
| Qwen→Llama | 128 | 0 | 0.96 | 0.96 | – | – |
| Qwen→Llama | 256 | 0 | 0.95 | 0.95 | – | – |
| Qwen→Llama | 512 | 0 | 0.98 | 0.98 | – | – |
| Qwen→Llama | 768 | 0 | 0.92 | 0.92 | – | – |
| Qwen→Llama | 850 | 0 | 0.91 | 0.91 | – | – |
| Qwen→Llama | 900 | 0 | 0.93 | 0.93 | – | – |
| Qwen→Llama | 950 | 4 | 0.95 | 0.97 | 0.26 | 0.75 |
| Qwen→Llama | 1000 | 25 | 0.73 | 0.91 | 0.30 | 0.28 |
| Qwen→Llama | 1015 | 54 | 0.42 | 0.96 | -0.04 | 0.48 |
| Qwen→Llama | 1023 | 83 | 0.27 | 0.97 | 0.13 | 0.42 |
| Llama→Qwen | 32 | 0 | 0.81 | 0.81 | – | – |
| Llama→Qwen | 128 | 0 | 0.82 | 0.82 | – | – |
| Llama→Qwen | 256 | 0 | 0.78 | 0.78 | – | – |
| Llama→Qwen | 512 | 0 | 0.87 | 0.87 | – | – |
| Llama→Qwen | 768 | 0 | 0.81 | 0.81 | – | – |
| Llama→Qwen | 850 | 0 | 0.85 | 0.85 | – | – |
| Llama→Qwen | 900 | 0 | 0.81 | 0.81 | – | – |
| Llama→Qwen | 950 | 0 | 0.78 | 0.78 | – | – |
| Llama→Qwen | 1000 | 0 | 0.80 | 0.80 | – | – |
| Llama→Qwen | 1015 | 0 | 0.88 | 0.88 | – | – |
| Llama→Qwen | 1023 | 0 | 0.81 | 0.81 | – | – |

Per-document NLLs come from a prefix-length sweep on stored captures; coverage is computed on CPU from the tokenizers alone.
