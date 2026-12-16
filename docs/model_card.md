# Model card: content tagger

## What it does
Reads a film's plot and returns tags from a fixed list of 40: 17 genres, 12 themes, 6 moods and
5 content advisories (`config/tags.yaml`). Each tag comes with a confidence.

Two stages:
1. **First stage**: ModernBERT-base fine-tuned as a 40-way multi-label classifier, served as
   8-bit ONNX on CPU. Every film goes through it.
2. **LLM**: films where the first stage is unsure (3 or more tags with probability in
   0.45-0.55) are re-tagged by an LLM. About 17-21% of films.

## Intended use
- Bulk tagging of a film catalogue for search, browse rows and reporting on tag mix.
- A first pass for human editors, not a final decision on advisories.

Not for: age ratings or anything legal, non-film content, plots that aren't in English.

## Training data
- 31,073 films from Wikipedia Movie Plots, deduplicated and filtered to plots of 50+ words.
  Split 24,618 train / 3,077 val / 3,078 catalogue holdout / 300 gold.
- **Silver labels**: Wikipedia genres through a mapping (81% of films get one), TMDB keywords for
  themes and advisories (3,634 matched films). No mood labels.
- **Distillation**: a teacher LLM (Qwen3-30B-A3B-Instruct, output constrained to the tag schema)
  labelled 8,000 train and 1,000 val films. Teacher labels replace silver for themes, moods and
  advisories; silver genres are kept where present. This is what lets the student learn moods
  and lifted it from 0.46 to 0.54 macro F1 on `gold_dev`.
- ModernBERT: 1,024 tokens (head 256 + tail), 3 epochs, lr 3e-5, effective batch 16,
  ~13 min on one GPU. Per-tag thresholds tuned on val.

## Evaluation data
300 gold films, split 100 `gold_dev` (all tuning and choices) and 200 `gold_test` (scored once,
at the end). **The gold labels are LLM drafts that haven't been reviewed by a person yet.** The
teacher is an LLM too, so absolute numbers, and the gap between the LLM and the student, may be
flattered. Treat them as provisional until the review is done.

## Metrics (`gold_test`, 200 films)
| model | macro F1 | micro F1 | $ per 1k titles |
|---|---|---|---|
| ModernBERT, 8-bit ONNX (first stage alone) | 0.520 | 0.535 | 0 |
| baseline: bge-small + logistic regression (33 tags) | 0.446 | 0.486 | 0 |
| teacher LLM alone | 0.539 | 0.582 | 0.33 |
| **cascade as served (21% routed)** | **0.537** | **0.547** | **0.07** |

Per group, first stage: genre 0.62, theme 0.41, mood 0.48, advisory 0.49. The cascade numbers use
the teacher as the LLM; the API will use Bedrock Qwen3 32B once it is active, so re-check them then.
Full comparison and error analysis: [`reports/evaluation.md`](../reports/evaluation.md).

## Known failure cases
- Over-tags dark content: survival, betrayal, tense, dark, violence and strong language are
  predicted far more often than the labels have them (survival precision 0.09).
- Under-tags romance and light moods: romance recall 0.34, romantic 0.16, light-hearted 0.44.
- Strong language: a plot summary rarely says how characters talk, so this tag is mostly a guess.
- Mood labels are subjective; "uplifting" is near random (F1 0.20 in the cascade).
- Very short plots carry little signal; long plots are cut to 1,024 tokens.
- Older films are over-represented in Wikipedia; modern streaming-era titles are fewer.

## Cost and speed
- First stage: 2.2 s median server time per film on the API Lambda (3,008 MB), 3.6 s p95;
  ~$0.11 per 1k API calls after the free tier.
- LLM: Bedrock Qwen3 32B list prices ($0.15 in / $0.62 out per 1M tokens), ~1,270 tokens in per
  film. At 21% routed: ~$0.07 per 1k titles.

## Versions
- Model: `modernbert_teacher`, exported with `tagger.models.export` (weight-only 8-bit, 280 MB).
- Prompt: `prompts/tagger_v2.txt`. The API reports both in every response.
