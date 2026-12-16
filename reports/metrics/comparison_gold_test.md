# Model comparison on gold_test

`_common` columns use the 33 tags all models cover.

| model | n_films | micro_f1_common | macro_f1_common | macro_f1_own | tags_own | invalid_rate | latency_p50_s | latency_p95_s | cost_usd |
|---|---|---|---|---|---|---|---|---|---|
| llm_teacher | 200 | 0.6086 | 0.5669 | 0.5391 | 40 | 0.0 | 0.094 | 0.094 | 0.0 |
| modernbert_onnx | 200 | 0.5482 | 0.535 | 0.5197 | 40 |  |  |  |  |
| baseline | 200 | 0.4859 | 0.4455 | 0.4455 | 33 |  |  |  |  |
