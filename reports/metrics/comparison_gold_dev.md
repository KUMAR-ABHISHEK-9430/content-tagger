# Model comparison on gold_dev

`_common` columns use the 33 tags all models cover.

| model | n_films | micro_f1_common | macro_f1_common | macro_f1_own | tags_own | invalid_rate | latency_p50_s | latency_p95_s | cost_usd |
|---|---|---|---|---|---|---|---|---|---|
| llm_teacher | 100 | 0.6009 | 0.5784 | 0.5678 | 40 | 0.01 | 0.144 | 0.144 | 0.0 |
| modernbert_teacher | 100 | 0.5407 | 0.5441 | 0.5379 | 40 |  |  |  |  |
| distilbert_teacher | 100 | 0.5404 | 0.5284 | 0.5164 | 40 |  |  |  |  |
| deberta_teacher | 100 | 0.5168 | 0.4916 | 0.497 | 40 |  |  |  |  |
| deberta_small | 100 | 0.4744 | 0.4647 | 0.4647 | 33 |  |  |  |  |
| distilbert_head | 100 | 0.5121 | 0.4638 | 0.4638 | 33 |  |  |  |  |
| distilbert_head_tail | 100 | 0.4834 | 0.4303 | 0.4303 | 33 |  |  |  |  |
| baseline | 100 | 0.4775 | 0.4183 | 0.4183 | 33 |  |  |  |  |
| llm_qwen15 | 100 | 0.1371 | 0.1113 | 0.0936 | 40 | 0.37 | 1.242 | 2.367 | 0.0 |
| llm_qwen05 | 100 | 0.1049 | 0.0636 | 0.0525 | 40 | 0.52 | 1.456 | 4.389 | 0.0 |
