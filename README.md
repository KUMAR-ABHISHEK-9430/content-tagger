# Content tagger

Tags films with genre, themes, mood and content advisories from their plot text.

A cheap first-stage classifier tags every title. Only the titles it is unsure about go to an
LLM. Every model is scored on a 300-film gold set. The service runs as a real-time API on AWS
Lambda, built with Terraform.

**Result** (`gold_test`, 200 films): the cascade sends 21% of films to the LLM and scores
0.537 macro F1, the same as the LLM on every film (0.539), at a fifth of the cost
($0.07 per 1k titles). Details in [`reports/evaluation.md`](reports/evaluation.md) and
[`docs/model_card.md`](docs/model_card.md).

```mermaid
flowchart LR
    C[client] -- "POST /tag (SigV4)" --> U[Lambda function URL]
    U --> L[Lambda container<br/>ModernBERT 8-bit ONNX]
    S[(S3<br/>model, index)] -. cold start .-> L
    L -- "3+ tags in 0.45-0.55" --> B[LLM on Bedrock<br/>off until enabled]
    L --> R[tags, confidences,<br/>path, versions]
    B --> R
    E[(ECR image)] -.-> L
```

> Status: done for now. Built: data, gold set, baseline, distilled ModernBERT, teacher LLM,
> cascade sweep, ONNX export, Lambda API, SageMaker comparison, final evaluation.
> Not built (see [Known limits](#known-limits)): the nightly batch with Bedrock batch inference
> and the CloudWatch monitoring, both waiting on Bedrock access.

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

# final numbers, once
python -m tagger.serve.score --split gold_test --final
python -m tagger.cascade score --first modernbert_onnx --llm llm_teacher --split gold_test --final
python -m tagger.evaluate.compare --split gold_test --final
```

The sweep replays saved predictions for every routing setting and writes
`reports/figures/cost_vs_f1.png`. Costs use Bedrock list prices from `cascade:` in the settings.

## Results (`gold_test`, 200 films)

| model | macro F1 | micro F1 | est. $ per 1k titles |
| --- | --- | --- | --- |
| baseline (bge-small + logistic regression, 33 tags) | 0.446 | 0.486 | 0 |
| ModernBERT trained on teacher labels, 8-bit ONNX | 0.520 | 0.535 | 0 |
| teacher LLM (Qwen3-30B-A3B) | 0.539 | 0.582 | 0.33 |
| **cascade as served, 21% of films to the LLM** | **0.537** | **0.547** | **0.07** |
| cascade, LLM decides uncertain tags only (99%) | 0.569 | 0.588 | 0.32 |

All choices were made on `gold_dev` (100 films) and `gold_test` was scored once. Scores fell by
0.03-0.04 from `gold_dev` to `gold_test`, but the order of the models held. Retrieved examples
made the LLM worse on `gold_dev` (0.568 to 0.527): they carry the teacher's own tags, so they add
no information. The gold labels are unreviewed LLM drafts, so treat the numbers as provisional.

![cost vs F1 on gold_dev](reports/figures/cost_vs_f1.png)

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

## Cost

With the LLM still off, a month on AWS is about $0.10: ECR storage for the API and SageMaker
images and S3 for the model and index. Lambda and the function URL stay inside the free tier at demo
volumes. At 21% routed, the LLM adds ~$0.07 per 1,000 titles on Bedrock list prices, and the
API itself is ~$0.11 per 1,000 calls past the free tier. To remove everything:
`cd infra/terraform && terraform destroy`.

## Known limits

- **Gold labels are unreviewed LLM drafts.** The teacher is also an LLM, which may flatter it.
- **No LLM in the live API yet.** Bedrock model access is pending, so the API runs the first
  stage only. The cascade numbers use the teacher (Qwen3-30B-A3B on a GPU), not Bedrock's
  Qwen3 32B; re-run the sweep when it is active.
- **Over-tags dark content** (survival, betrayal, tense, violence, strong language) and
  under-tags romance and light moods. See the error analysis in `reports/evaluation.md`.
- **Not built**: the nightly batch (EventBridge, Step Functions, Bedrock batch, Athena),
  CloudWatch metrics, the drift job, alarms, and deploys from CI. CI runs lint, tests and
  `terraform validate` only.
- English plots from Wikipedia, mostly older films. Cold start on Lambda is ~6 s.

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
docker/          Lambda image for the API, SageMaker serverless image
infra/terraform/ AWS resources: bucket, ECR, Lambda + function URL, optional SageMaker endpoint
reports/         evaluation.md, metrics and figures from real runs
docs/            model card
```
