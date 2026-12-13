# Release data

## Calibration texts

`calib/calibration_texts.jsonl` holds the 500 documents used to fit the within-family maps (Qwen3-8B → Qwen3-32B), one JSON object per
line with `text` and its `sha256`.

| | |
|---|---|
| Source | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), subset `sample-10BT`, split `train` |
| Revision | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| Selection | the first 500 documents, in stream order, with at least 1025 Qwen3-8B tokens |
| Length | full text; the capture stage uses the first 1024 tokens |
| License | ODC-By-1.0 |
| SHA-256 of the file | `07144742fc768102dcc5b109dfc020e71507892466ffad376e411481bffdffdf` |
| Code | `_calibration_texts` in `src/kvport/cloud/within_family.py` |

The cross-family maps use a different list that is **not** included here. `prepare_corpus` in `src/kvport/cloud/capture.py` rebuilds it
from the same dataset revision: the first 956 documents with at least 1024 Llama-3.1 content tokens, each cut to 1024 of them, split in
order into train (500), selection (100), dev (100) and test (256).

The texts are public web pages and may contain names and contact details that appeared on them.

Verify the file:

```bash
cd release/calib && shasum -a 256 -c SHA256SUMS
```

`INDEX.json` and `INDEX.docs.jsonl` list every captured cross-family cache (train, selection, dev and test, both models) with its shape and hash. The
caches themselves are not distributed.

## Smoke check

`reproduce.sh` runs the cache injection test on a toy model and checks the repository layout. It needs no GPU.
