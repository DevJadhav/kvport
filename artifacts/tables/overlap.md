**Tokens matching the native-prefill greedy continuation before the first divergence**

| Dataset | Direction | arm | mean | median | IQR | ≥8 tokens | ≥16 tokens | match@16 | match@64 |
|---|---|---|---|---|---|---|---|---|---|
| FineWeb-Edu dev | Qwen→Llama | kvport (free-run) | 3.3 | 2 | 1–5 | 0.13 | 0.02 | 0.25 | 0.08 |
| FineWeb-Edu dev | Qwen→Llama | cold (free-run) | 0.2 | 0 | 0–0 | 0.00 | 0.00 | 0.03 | 0.01 |
| FineWeb-Edu dev | Qwen→Llama | native (teacher-forced) | 118.0 / 256.0 | 69 / 256 | 256–256 | 1.00 | 1.00 |  |  |
| FineWeb-Edu dev | Qwen→Llama | selfcache (teacher-forced) | 110.3 / 256.0 | 66 / 256 | 256–256 | 1.00 | 1.00 |  |  |
| FineWeb-Edu dev | Qwen→Llama | kvport (teacher-forced) | 3.3 / 33.5 | 2 / 14 | 5–31 | 0.67 | 0.44 |  |  |
| FineWeb-Edu dev | Qwen→Llama | kvport_stored (teacher-forced) | 0.8 / 19.6 | 0 / 2 | 0–13 | 0.33 | 0.23 |  |  |
| FineWeb-Edu dev | Qwen→Llama | cold (teacher-forced) | 0.2 / 1.8 | 0 / 1 | 0–2 | 0.05 | 0.01 |  |  |
| FineWeb-Edu dev | Llama→Qwen | kvport (free-run) | 1.8 | 1 | 0–3 | 0.04 | 0.00 | 0.14 | 0.05 |
| FineWeb-Edu dev | Llama→Qwen | cold (free-run) | 0.2 | 0 | 0–0 | 0.00 | 0.00 | 0.04 | 0.02 |
| FineWeb-Edu dev | Llama→Qwen | native (teacher-forced) | 80.0 / 256.0 | 36 / 256 | 256–256 | 1.00 | 1.00 |  |  |
| FineWeb-Edu dev | Llama→Qwen | selfcache (teacher-forced) | 91.8 / 255.9 | 50 / 256 | 256–256 | 1.00 | 1.00 |  |  |
| FineWeb-Edu dev | Llama→Qwen | kvport (teacher-forced) | 1.8 / 23.5 | 1 / 6 | 2–13 | 0.45 | 0.22 |  |  |
| FineWeb-Edu dev | Llama→Qwen | kvport_stored (teacher-forced) | 1.8 / 23.5 | 1 / 6 | 2–13 | 0.45 | 0.22 |  |  |
| FineWeb-Edu dev | Llama→Qwen | cold (teacher-forced) | 0.2 / 2.7 | 0 / 1 | 0–2 | 0.06 | 0.02 |  |  |
| WikiText-2 | Qwen→Llama | kvport (free-run) | 1.9 | 1 | 0–3 | 0.05 | 0.00 | 0.18 | 0.06 |
| WikiText-2 | Qwen→Llama | cold (free-run) | 0.2 | 0 | 0–0 | 0.00 | 0.00 | 0.02 | 0.01 |
| WikiText-2 | Qwen→Llama | native (teacher-forced) | 67.2 / 128.0 | 59 / 128 | 128–128 | 1.00 | 1.00 |  |  |
| WikiText-2 | Qwen→Llama | selfcache (teacher-forced) | 58.0 / 128.0 | 43 / 128 | 128–128 | 1.00 | 1.00 |  |  |
| WikiText-2 | Qwen→Llama | kvport (teacher-forced) | 1.9 / 10.1 | 1 / 5 | 2–11 | 0.39 | 0.14 |  |  |
| WikiText-2 | Qwen→Llama | kvport_stored (teacher-forced) | 0.3 / 5.1 | 0 / 1 | 0–3 | 0.13 | 0.03 |  |  |
| WikiText-2 | Qwen→Llama | cold (teacher-forced) | 0.2 / 1.5 | 0 / 0 | 0–2 | 0.02 | 0.00 |  |  |
| WikiText-2 | Llama→Qwen | kvport (free-run) | 1.1 | 0 | 0–1 | 0.01 | 0.00 | 0.13 | 0.05 |
| WikiText-2 | Llama→Qwen | cold (free-run) | 0.2 | 0 | 0–0 | 0.00 | 0.00 | 0.03 | 0.02 |
| WikiText-2 | Llama→Qwen | native (teacher-forced) | 46.7 / 128.0 | 33 / 128 | 128–128 | 1.00 | 1.00 |  |  |
| WikiText-2 | Llama→Qwen | selfcache (teacher-forced) | 42.4 / 128.0 | 30 / 128 | 128–128 | 1.00 | 1.00 |  |  |
| WikiText-2 | Llama→Qwen | kvport (teacher-forced) | 1.1 / 2.8 | 0 / 2 | 0–4 | 0.07 | 0.01 |  |  |
| WikiText-2 | Llama→Qwen | kvport_stored (teacher-forced) | 1.1 / 2.8 | 0 / 2 | 0–4 | 0.07 | 0.01 |  |  |
| WikiText-2 | Llama→Qwen | cold (teacher-forced) | 0.2 / 1.0 | 0 / 0 | 0–1 | 0.03 | 0.00 |  |  |

Free-run rows compare two greedy decodes. Teacher-forced rows feed the native continuation and report raw / margin-aware lengths (a miss where native's own top-2 logit margin is below 1.0 is skipped); IQR and survival are margin-aware. The native row is the numerical noise ceiling.
