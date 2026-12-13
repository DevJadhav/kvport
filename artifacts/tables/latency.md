**Handoff latency at matched context length (H100, median of 18 contexts)**

| Direction | tokens | other | map | boot. | TTFT | cold, eager | speedup | cold, SDPA | speedup |
|---|---|---|---|---|---|---|---|---|---|
| Qwen→Llama | 512 | 3.6 | 6.5 | 23.0 | 33.2 | 26.5 | 0.80× | 23.5 | 0.71× |
| Qwen→Llama | 1024 | 5.4 | 11.8 | 23.8 | 40.8 | 50.4 | 1.23× | 35.3 | 0.86× |
| Qwen→Llama | 1536 | 7.0 | 16.9 | 22.9 | 46.8 | 93.6 | 2.00× | 53.5 | 1.14× |
| Qwen→Llama | 2048 | 8.7 | 22.8 | 23.2 | 54.6 | 134.4 | 2.46× | 69.9 | 1.28× |
| Qwen→Llama | 3072 | 12.3 | 32.2 | 24.3 | 68.7 | 239.9 | 3.49× | 105.7 | 1.54× |
| Qwen→Llama | 4096 | 15.7 | 42.9 | 24.7 | 83.4 | 370.8 | 4.45× | 141.7 | 1.70× |
| Llama→Qwen | 512 | 3.5 | 7.3 | 34.9 | 45.8 | 40.1 | 0.88× | 31.2 | 0.68× |
| Llama→Qwen | 1024 | 5.0 | 12.8 | 33.5 | 51.3 | 58.2 | 1.13× | 40.8 | 0.79× |
| Llama→Qwen | 1536 | 6.7 | 18.5 | 33.3 | 58.9 | 106.9 | 1.81× | 60.9 | 1.03× |
| Llama→Qwen | 2048 | 8.2 | 24.1 | 36.1 | 68.4 | 153.0 | 2.24× | 79.2 | 1.16× |
| Llama→Qwen | 3072 | 11.5 | 35.3 | 36.3 | 83.1 | 272.6 | 3.28× | 119.7 | 1.44× |
| Llama→Qwen | 4096 | 14.5 | 46.6 | 35.4 | 96.7 | 417.9 | 4.32× | 159.8 | 1.65× |

Times in ms; TTFT is the sum of the stages (other = strip, transport, RoPE, inject). Cold is a measured receiver prefill of the same tokens: eager attention with logits at every position, and SDPA attention with last-position logits only. The source cache is assumed to exist already.
