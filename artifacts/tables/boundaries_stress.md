**Endpoint transport on the stress slices with the real tokenizers (100 prompts per slice)**

| slice | Direction | span errors | exact endpoint | max lag (bytes) | repeated source | source tokens sharing bytes | tokens src / tgt |
|---|---|---|---|---|---|---|---|
| digits | Qwen→Llama | 0 | 100.0% | 0 | 0.0% | 0.0% | 413 / 145 |
| digits | Llama→Qwen | 0 | 35.1% | 2 | 64.9% | 0.0% | 145 / 413 |
| code | Qwen→Llama | 0 | 100.0% | 0 | 0.0% | 0.0% | 302 / 280 |
| code | Llama→Qwen | 0 | 92.8% | 1 | 7.2% | 0.0% | 280 / 302 |
| multilingual_multibyte | Qwen→Llama | 0 | 100.0% | 0 | 8.7% | 7.7% | 311 / 277 |
| multilingual_multibyte | Llama→Qwen | 0 | 89.2% | 4 | 18.5% | 8.7% | 277 / 311 |
| whitespace_punct | Qwen→Llama | 0 | 100.0% | 0 | 0.0% | 0.0% | 370 / 355 |
| whitespace_punct | Llama→Qwen | 0 | 95.9% | 1 | 4.1% | 0.0% | 355 / 370 |
| boundary_heavy | Qwen→Llama | 0 | 100.0% | 0 | 0.0% | 0.0% | 97 / 94 |
| boundary_heavy | Llama→Qwen | 0 | 97.1% | 1 | 2.9% | 0.0% | 94 / 97 |
