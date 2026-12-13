**Tokenizer-boundary statistics on the 100 dev documents, by evaluation geometry**

| geometry | Direction | exact endpoint | mean lag (bytes) | max lag | repeated source | source never used | docs with uncovered tail | uncovered rows med / mean / max |
|---|---|---|---|---|---|---|---|---|
| matched | Qwen→Llama | 100.00% | 0.000 | 3 | 0.02% | 2.07% | 0% | 0 / 0.0 / 0 |
| matched | Llama→Qwen | 97.97% | 0.028 | 5 | 2.04% | 0.02% | 2% | 0 / 0.0 / 2 |
| stored | Qwen→Llama | 98.23% | 1.826 | 479 | 1.78% | 2.07% | 83% | 13 / 18.0 / 99 |
| stored | Llama→Qwen | 97.97% | 0.028 | 5 | 2.04% | 2.13% | 0% | 0 / 0.0 / 0 |

Stored = calibration captures (both grids cropped to 1024 tokens). Matched = source cut at the receiver prefix's last byte.
