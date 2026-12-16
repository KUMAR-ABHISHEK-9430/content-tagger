# Content tagger

Tags films with genre, themes, mood and content advisories from their plot text.

A cheap first-stage classifier tags every title. Only the titles it is unsure about go to an
LLM on Amazon Bedrock, which gets similar titles from a FAISS index as examples. Every model is
scored on a hand-labelled gold set. The service runs as a real-time API and as a nightly batch,
both on AWS and both built with Terraform.

> Status: week 10 of 12. The real-time API runs on Lambda (ONNX ModernBERT first stage,
> cascade routing to an LLM), deployed with Terraform. The nightly batch comes in week 11.

## Tags

40 tags in four groups, defined in [`config/tags.yaml`](config/tags.yaml):

| Group | Tags |
| --- | --- |
| Genre (17) | action, adventure, animation, biography, comedy, crime, documentary, drama, family, fantasy, horror, musical, romance, science fiction, thriller, war, western |
| Theme (12) | coming of age, revenge, family conflict, friendship, survival, betrayal, redemption, political intrigue, forbidden love, good vs evil, identity, loss and grief |
| Mood (6) | dark, light-hearted, tense, uplifting, romantic, melancholic |
| Advisory (5) | violence, sexual content, substance use, strong language, frightening scenes |

## Data

Download into `data/raw/` (not committed):

- [Wikipedia Movie Plots](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots): `wiki_movie_plots_deduped.csv`
- [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata): `tmdb_5000_movies.csv`

Labels:

- **Silver genres** come from the Wikipedia `Genre` column through [`config/genre_map.yaml`](config/genre_map.yaml).
- **Silver themes** come from TMDB keywords through [`config/keyword_map.yaml`](config/keyword_map.yaml),
  only for films that match a TMDB film (title + year within one year).
- **Gold set**: 300 films labelled by hand with `scripts/label_gold.py`, split into `gold_dev` (100)
  and `gold_test` (200). `gold_test` is used once, for the final numbers.

A film with no mapped genre or no TMDB match has *unknown* labels for that group, not negative
ones. The baseline skips those cells when training.

## Run locally

```bash
uv venv --python 3.11 && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
uv pip install -e ".[dev,embed]"

python -m tagger.data.prepare                  # clean, match, split, sample the gold set
python scripts/label_gold.py --labeller you    # label the gold set (resumable)
python -m tagger.models.baseline train         # embeddings + logistic regression, thresholds on val
python -m tagger.models.baseline score --split gold_dev
```

Fine-tuned encoders and the LLM tagger (a CUDA build of torch is strongly recommended):

```bash
uv pip install -e ".[train,llm,track]"

python -m tagger.models.encoder train --run distilbert_head --max-train 2000   # quick check
python -m tagger.models.encoder train --run distilbert_head_tail
python -m tagger.models.encoder score --run distilbert_head_tail --split gold_dev

python -m tagger.llm.run --backend qwen05 --split gold_dev   # local Hugging Face model
python -m tagger.evaluate.compare --split gold_dev           # one table for every model

mlflow ui --backend-store-uri sqlite:///mlflow.db            # runs, params and metrics
```

Encoder runs (checkpoint, truncation, batch size) and LLM backends are listed in
`config/settings.yaml`. LLM prompts are versioned files in [`prompts/`](prompts/); every call is
logged with its prompt version, tokens, latency and cost. A Bedrock backend is there too, and
refuses runs over 50 films without `--allow-over-50`.

MLflow runs locally against a SQLite file. SageMaker's managed MLflow bills per hour while the
server is up, so it isn't used.

Retrieval and the cascade:

```bash
uv pip install -e ".[retrieval,plots]"

python -m tagger.retrieval.index build                               # FAISS over teacher-labelled films
python -m tagger.llm.run --backend teacher --split gold_dev --examples 5
python -m tagger.cascade sweep --first modernbert_teacher --llm llm_teacher
```

The sweep replays saved predictions for every routing setting and writes
`reports/figures/cost_vs_f1.png`. Costs use Bedrock list prices from `cascade:` in the settings.

## Results so far (`gold_dev`, 100 films)

| model | macro F1 | micro F1 | est. $ per 1k titles |
| --- | --- | --- | --- |
| baseline (bge-small + logistic regression) | 0.418 | 0.478 | 0 |
| ModernBERT trained on teacher labels | 0.538 | 0.542 | 0 |
| teacher LLM (Qwen3-30B-A3B) | 0.568 | 0.596 | 0.33 |
| teacher LLM + 5 retrieved examples | 0.527 | 0.575 | 0.35 |
| cascade, 22% of films to the LLM | 0.565 | 0.573 | 0.07 |
| cascade, LLM decides uncertain tags only (76%) | 0.577 | 0.584 | 0.25 |

Retrieved examples made the LLM worse: they carry the teacher's own tags, so they add no new
information and the model copies tags from loosely similar films. 100 films is a small set;
differences under about 0.02 are noise. Final numbers come from `gold_test` in week 12.

## Real-time API

`POST /tag` with `{"title": ..., "plot": ...}` on a Lambda function URL (IAM auth). It returns
tags with confidences, the path taken (`first_stage` or `llm`), model and prompt versions and
latency. The first stage is the ModernBERT run exported to ONNX with 8-bit weights; films with
3 or more tags in the 0.45-0.55 band go to the LLM (switched off until Bedrock is enabled).

```bash
uv pip install -e ".[serve,export,aws]"
python -m tagger.models.export --run modernbert_teacher   # ONNX + a check against torch
python -m tagger.serve.app "Heat" "A crew of thieves ..."  # local, no AWS

cd infra/terraform && terraform init && terraform apply    # bucket, ECR, Lambda, URL
python scripts/call_api.py --url <api_url> --bench 50      # signed calls, latency summary
```

Image: `docker/api.Dockerfile` (Lambda Python 3.12 base, onnxruntime, no torch), ~260 MB in
ECR. Build with `--platform linux/amd64 --provenance=false`.

| path | cold start | warm p50 | warm p95 | model p50 | est. $ per 1k calls* |
| --- | --- | --- | --- | --- | --- |
| Lambda 2,048 MB | 13.2 s | 3.3 s | 5.3 s | 3.0 s | ~0.10 |
| **Lambda 3,008 MB (default)** | 6.3 s | **2.5 s** | **3.8 s** | 2.1 s | ~0.11 |
| SageMaker serverless 3,072 MB | ~3.1 s** | 3.7 s | 4.9 s | 2.0 s | ~0.13 |

Client round trips to ap-south-1 over 50 `gold_dev` plots (up to 1,024 tokens). Lambda gives
CPU in proportion to memory, so 3,008 MB is faster for about the same money. The SageMaker
endpoint runs the same container code and the model is as fast there, but every call pays
~1.2 s more on the way through SageMaker's invoke path, so the API stays on Lambda only (the
endpoint is in Terraform behind `enable_serverless`, off). *After free tiers, list prices; LLM
calls not included. **The endpoint may have been warmed by its health checks just before.

Settings live in [`config/settings.yaml`](config/settings.yaml). Any key can be overridden with an
environment variable, e.g. `TAGGER__DATA__MIN_PLOT_WORDS=80`.

## Tests

```bash
ruff check . && ruff format --check .
pytest
```

## Layout

```
src/tagger/      package: data, models, retrieval, llm, cascade, serve, evaluate, common
config/          tags.yaml, genre_map.yaml, keyword_map.yaml, settings.yaml
prompts/         versioned LLM prompts
scripts/         label_gold.py, bedrock_check.py, call_api.py, pack_molab.py
tests/           unit tests and a small end-to-end test
docker/          Lambda image for the API
infra/terraform/ AWS resources: bucket, ECR, Lambda + function URL
reports/         metrics and data summaries from real runs
```
