**HellaSwag validation accuracy (acc_norm) of the receiver by context cache**

| Direction | n | native prefill | KVPort | no context | KVPort − native | retention | gap recovered | same choice as native (KVPort / none) |
|---|---|---|---|---|---|---|---|---|
| Qwen→Llama | 1000 | 0.669 [0.640, 0.698] | 0.600 [0.570, 0.630] | 0.413 [0.383, 0.444] | -0.069 [-0.090, -0.049] | 0.897 | 0.73 | 0.860 / 0.569 |
| Llama→Qwen | 1000 | 0.661 [0.632, 0.690] | 0.558 [0.527, 0.589] | 0.396 [0.365, 0.427] | -0.103 [-0.131, -0.074] | 0.844 | 0.61 | 0.732 / 0.561 |

The cache holds the context minus its last token; each ending is scored as a continuation and normalised by its length. 95% item bootstrap. Contexts are short (median 30 tokens).
