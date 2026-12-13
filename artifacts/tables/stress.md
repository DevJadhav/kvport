**KVPort on the constructed stress prompts (matched coverage, real tokenizers, GPU)**

| Direction | slice | n | prefix (median) | NLL token 1: native / KVPort / cold | recovery | NLL tokens 2–8: native / KVPort / cold | recovery |
|---|---|---|---|---|---|---|---|
| Qwen→Llama | digits | 20 | 137 | 0.01 / 0.58 / 9.23 | 0.94 | 3.32 / 3.50 / 3.45 | -0.33 |
| Qwen→Llama | code | 20 | 272 | 0.00 / 4.24 / 9.06 | 0.53 | 0.04 / 2.42 / 5.30 | 0.55 |
| Qwen→Llama | multilingual_multibyte | 20 | 269 | 0.00 / 0.01 / 4.77 | 1.00 | 0.94 / 3.78 / 7.66 | 0.58 |
| Qwen→Llama | whitespace_punct | 20 | 347 | 0.00 / 6.29 / 13.89 | 0.55 | 4.09 / 6.74 / 8.00 | 0.32 |
| Qwen→Llama | boundary_heavy | 20 | 86 | 0.01 / 5.67 / 5.86 | 0.03 | 0.03 / 2.30 / 5.39 | 0.58 |
| Qwen→Llama | all slices | 100 | 269 | 0.00 / 3.36 / 8.56 | 0.61 | 1.68 / 3.75 / 5.96 | 0.52 |
| Llama→Qwen | digits | 20 | 404 | 0.00 / 4.35 / 3.22 | -0.35 | 3.15 / 4.14 / 3.30 | -5.69 |
| Llama→Qwen | code | 20 | 295 | 0.00 / 3.93 / 7.25 | 0.46 | 0.01 / 0.90 / 4.69 | 0.81 |
| Llama→Qwen | multilingual_multibyte | 20 | 304 | 0.00 / 7.33 / 6.25 | -0.17 | 0.90 / 6.70 / 5.97 | -0.14 |
| Llama→Qwen | whitespace_punct | 20 | 363 | 0.00 / 7.50 / 6.92 | -0.08 | 4.03 / 7.43 / 7.63 | 0.06 |
| Llama→Qwen | boundary_heavy | 20 | 88 | 0.01 / 4.12 / 7.84 | 0.47 | 0.02 / 3.34 / 5.25 | 0.37 |
| Llama→Qwen | all slices | 100 | 304 | 0.00 / 5.45 / 6.30 | 0.13 | 1.62 / 4.50 / 5.37 | 0.23 |

The last eight tokens of each prompt are scored. The prompts are short, synthetic and repetitive, so native prefill predicts most of them almost perfectly.
