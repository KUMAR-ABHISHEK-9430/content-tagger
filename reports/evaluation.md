# Evaluation

Final numbers on `gold_test` (200 films), scored once at the end. Everything was tuned on
`gold_dev` (100 films): thresholds, the model choice and the routing band.

> **Caveat**: the gold labels are LLM drafts that haven't been reviewed by a person yet
> (`n_draft_labels` = 200 of 200). The teacher LLM is an LLM too, which can flatter it. Re-run
> `python -m tagger.evaluate.compare --split gold_test --final` after the review.

## Method comparison

All on `gold_test`. Macro F1 over each model's own tags; the cascade rows are scored on the 40
tags the first stage covers.

| method | macro F1 | micro F1 | routed to LLM | est. $ per 1k titles |
|---|---|---|---|---|
| baseline: bge-small + logistic regression (33 tags) | 0.446 | 0.486 | 0% | 0 |
| ModernBERT on teacher labels, 8-bit ONNX (served) | 0.520 | 0.535 | 0% | 0 |
| teacher LLM alone (Qwen3-30B-A3B) | 0.539 | 0.582 | 100% | 0.33 |
| **cascade, served band** (film, 0.45-0.55, >=3 tags) | **0.537** | **0.547** | **21%** | **0.07** |
| cascade, `gold_dev` sweep pick (tags, 0.25-0.85, >=5) | 0.569 | 0.588 | 99% | 0.32 |

On the 33 tags every model covers: LLM 0.567, ModernBERT 0.535, baseline 0.446
([`comparison_gold_test.md`](metrics/comparison_gold_test.md)).

Per tag group, macro F1:

| model | genre | theme | mood | advisory |
|---|---|---|---|---|
| baseline | 0.57 | 0.28 | n/a | 0.42 |
| ModernBERT (ONNX) | 0.62 | 0.41 | 0.48 | 0.49 |
| teacher LLM | 0.69 | 0.43 | 0.44 | 0.39 |

## What held up from `gold_dev`

| | `gold_dev` | `gold_test` |
|---|---|---|
| ModernBERT ONNX | 0.556 | 0.520 |
| teacher LLM | 0.568 | 0.539 |
| served cascade | 0.575 (17% routed) | 0.537 (21% routed) |
| tags-mode pick | 0.601 | 0.569 |

- Everything drops about 0.03-0.04 on test. That is the size of the noise on 100 films, and
  part of it is the choices themselves being fitted on `gold_dev`.
- The ordering held: baseline < ModernBERT < cascade ≈ LLM < tags-mode cascade.
- The routing share was stable (17% to 21%), so the cost estimate holds.

## Chosen operating point

**Served band: film mode, 0.45-0.55, at least 3 uncertain tags.** It routes 21% of films and
gets the same macro F1 as sending every film to the LLM (0.537 against 0.539) at a fifth of the
cost ($0.07 against $0.33 per 1k titles).

The tags-mode pick from the sweep is 0.03 better, but it sends almost every film to the LLM, so
it costs as much as the LLM alone. With Bedrock not active yet and labels unreviewed, the cheap
band is the sensible default. If the review confirms the gap, switching is a config change
(`serve.route` in `config/settings.yaml`).

## Serving comparison

Client round trips to ap-south-1, 50 `gold_dev` plots, first stage only.

| path | cold start | warm p50 | warm p95 | model p50 | est. $ per 1k calls |
|---|---|---|---|---|---|
| Lambda 2,048 MB | 13.2 s | 3.3 s | 5.3 s | 3.0 s | ~0.10 |
| **Lambda 3,008 MB (served)** | 6.3 s | **2.5 s** | **3.8 s** | 2.1 s | ~0.11 |
| SageMaker serverless 3,072 MB | ~3.1 s* | 3.7 s | 4.9 s | 2.0 s | ~0.13 |

The model runs equally fast on both. SageMaker adds about 1.2 s per call in its invoke path and
needs ~7 minutes to create, so the API stays on Lambda. *Possibly warmed by health checks.

The 8-bit ONNX export agrees with the torch model on 99.8% of tag decisions (`gold_dev` macro F1
0.556 against 0.559) at 280 MB. Dynamic int8 (weights and activations) lost 7 points, from
activation outliers; weight-only 8-bit fixed it.

## Error analysis

Served cascade on `gold_test`. Predicts 8.1 tags per film against 6.5 in the labels: precision
0.49, recall 0.61.

**Too many tags** (false positives):

| tag | support | false pos. | precision |
|---|---|---|---|
| survival | 12 | 101 | 0.09 |
| tense | 79 | 99 | 0.43 |
| violence | 99 | 82 | 0.55 |
| betrayal | 33 | 80 | 0.22 |
| dark | 37 | 63 | 0.36 |
| strong language | 16 | 58 | 0.16 |

The darker themes and advisories fire on any plot with conflict. Their thresholds, tuned on val
against teacher labels, came out low (0.35-0.6, median over all tags 0.70), so the teacher's
generosity with these tags carried over; the draft gold labels are stricter. Strong language is almost never stated in a plot summary, so it is mostly a guess.

**Too few tags** (false negatives):

| tag | support | missed | recall |
|---|---|---|---|
| romance | 62 | 41 | 0.34 |
| light-hearted | 64 | 36 | 0.44 |
| drama | 96 | 28 | 0.71 |
| romantic (mood) | 31 | 26 | 0.16 |
| action | 50 | 24 | 0.52 |
| family | 26 | 20 | 0.23 |

Romance and the light moods are under-called: the model is precise on them (0.83-0.96) but
cautious. Their thresholds came out high on val (0.75-0.85).

**Where routing helps**: on the 41 routed films the LLM is clearly better than ModernBERT
(micro F1 0.58 against 0.52). But it is also better on the films that are not routed (0.58
against 0.54), so the band finds hard films but doesn't isolate all of the LLM's advantage.

**Plot length**: ModernBERT is weakest on short plots (50-244 words: micro F1 0.49, against
0.55 for longer ones). Longer than 1,024 tokens is cut, but scores don't drop for the longest
third, so the head-plus-tail truncation works.

## What would improve it most
1. Review the gold labels. Every number here depends on them.
2. Re-tune per-tag thresholds on reviewed labels, mainly survival, betrayal, strong language
   (too low) and romance, light-hearted, romantic (too high).
3. Re-label the train set with the teacher using a stricter prompt for the advisory and dark
   theme tags, then retrain the student.
4. Once Bedrock is active, re-run the sweep with the actual serving LLM (Qwen3 32B) instead of
   the teacher, since the cascade numbers assume the teacher's quality.

## How to reproduce
```bash
python -m tagger.serve.score --split gold_test --final              # served ONNX model
python -m tagger.models.baseline score --split gold_test --final
python -m tagger.llm.run --backend teacher --split gold_test --final  # GPU (molab)
python -m tagger.cascade score --first modernbert_onnx --llm llm_teacher --split gold_test --final
python -m tagger.evaluate.compare --split gold_test --final
```
