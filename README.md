# Urdu classifier: MLOps pipeline

[![CI](https://github.com/shace-tariq/urdu-mlops-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/shace-tariq/urdu-mlops-serving/actions/workflows/ci.yml)

**Try it: [urdu-classifier-api.onrender.com](https://urdu-classifier-api.onrender.com)** · [API docs](https://urdu-classifier-api.onrender.com/docs) (free hosting, so the first load after a quiet spell can take a minute or two)

Repo: https://github.com/shace-tariq/urdu-mlops-serving

My [fine-tuned Urdu news classifier](https://huggingface.co/shace/urdu-news-classifier) (XLM-RoBERTa, from [project 2](https://github.com/shace-tariq/urdu-news-classifier)) with a production lifecycle around it: tracked training, a model registry with a promotion gate, an API in Docker, CI, and drift monitoring.

```mermaid
flowchart LR
  HF[(Hugging Face dataset<br/>pinned revision)] --> DVC[DVC pipeline<br/>fetch, prepare, train]
  DVC -- "params, metrics, model" --> ML[(MLflow<br/>tracking + registry)]
  ML --> GATE{promote:<br/>beats production<br/>on validation?}
  GATE -- "moves the alias" --> ML
  ML -- "production alias" --> API[FastAPI<br/>/predict /health /drift]
  API -- /metrics --> PROM[Prometheus<br/>+ alert rules]
  PROM --> GRAF[Grafana dashboard]
```

![Home page after classifying a sports story](docs/home.png)

![Grafana dashboard while traffic drifts](docs/grafana.png)

## Run it

Needs Docker only. The production model is in the repo (`model/`, 112 MB), so there is nothing to train first.

```bash
git clone https://github.com/shace-tariq/urdu-mlops-serving && cd urdu-mlops-serving
docker compose up --build
```

| What | Where |
|---|---|
| Home page | http://localhost:8000 |
| API docs | http://localhost:8000/docs |
| MLflow runs and registry | http://localhost:5000 |
| Grafana dashboard | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "پاکستان کرکٹ ٹیم نے آج سری لنکا کو ہرا کر سیریز اپنے نام کر لی"}'
```

```json
{"label": "sports", "confidence": 0.99, "scores": {"business": 0.0, "...": 0.0}, "in_scope": true,
 "model": {"name": "urdu-news-classifier", "version": "1"}}
```

`in_scope` is false when the text is mostly not Urdu. The model always picks one of its four classes (business, entertainment, science_tech, sports), so ignore the label in that case. `/predict/batch` takes up to 64 texts.

## Train, compare, promote

```bash
python -m venv .venv && .venv\Scripts\activate    # Windows (source .venv/bin/activate elsewhere)
pip install -r requirements.txt

dvc repro                                         # download, clean, split, train (about 4 minutes)
python -m newsops.train --C 4 --ngram-max 1       # another run to compare
python -m newsops.registry list
python -m newsops.registry promote                # best run, only if it beats production
```

Runs go to a local `mlflow.db`. To use the compose stack's MLflow instead, set `MLFLOW_TRACKING_URI=http://localhost:5000`. The API there picks up a promoted version within 15 seconds, without a restart. `registry rollback` goes back to the previous one.

| Run | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| **Fine-tuned XLM-RoBERTa, shrunk to 8-bit (production)** | **0.965** | **0.967** |
| TF-IDF 1+2-grams, C=10 (production before that) | 0.960 | 0.965 |
| TF-IDF 1-grams, C=4 | 0.959 | |
| TF-IDF 1+2-grams, C=4 (project 2's baseline) | 0.958 | 0.963 (from project 2) |

![The three TF-IDF runs in MLflow](docs/mlflow.png)

All four are close. The gate only asks for a higher score on the same validation articles, so a small gain is not proof of a better model: on the test articles, project 2 found the full-size fine-tuned model and a tuned TF-IDF statistically tied. Shrinking cost nothing measurable (0.967, against 0.966 at full size). The test split is scored only for the version that is promoted.

## Swap in the fine-tuned model

The API only knows "texts in, probabilities out", so the transformer from project 2 is just another version:

```bash
pip install -r requirements-transformers.txt
python -m newsops.register_transformer shace/urdu-news-classifier --max-length 256
python -m newsops.registry promote
python -m newsops.registry export      # then commit model/
```

Registering also shrinks the model from 1.1 GB to about 110 MB, so it runs without PyTorch on a free host. It drops the tokens Urdu text does not need (250,002 to about 31,000) and stores the weights as 8-bit integers. The kept tokens come from the training split plus every token in Arabic script, because the training data never contains آ and would lose common words such as آج. Validation is scored on the shrunk model, so any accuracy it loses counts in the promotion gate.

Measured in a container with 512 MB and 0.1 CPU:

| | |
|---|---:|
| Memory | about 330 MB, also under load |
| Headline | 0.2 s |
| Full article | 1.2 s, up to 2.5 s |

The host's processor matters: one without 8-bit (VNNI) instructions will be slower.

## Monitoring

Each model version carries a reference: the labels, confidences and text lengths of its own predictions on the validation split. The API compares its last 1,000 predictions with that reference using PSI (population stability index), and reports nothing until it has 200, because smaller samples look drifted by chance.

| PSI | Reading |
|---|---|
| below 0.1 | stable |
| 0.1 to 0.25 | worth a look |
| above 0.25 for 5 minutes | `PredictionDrift` alert in Prometheus |

See it move: `python scripts/simulate_traffic.py` sends normal articles, then short, mostly science ones. Alerts show in Prometheus; no notifications are set up. The prediction log stores label, confidence, length and version, never the text.

## How I'd retrain

1. A drift alert fires, or a month has passed. Drift says the input changed, not that the model is wrong, so first label about 200 recent articles by hand and measure macro-F1 on them. (The log holds no text, so the articles come from the source, not from the log.)
2. If the score dropped, add the labelled articles to the training data and run `dvc repro`. DVC and MLflow record which data made which model.
3. `registry promote` blocks anything that does not beat production on validation. Keep some of the new articles in validation, or the gate only measures the old world.
4. Watch the dashboard after the swap, and `registry rollback` if it looks wrong.

## Limits

- The drift window is in memory: one worker per container, and it empties on restart.
- MLflow, Prometheus and the API have no login. Compose binds them to localhost; see [DEPLOY.md](DEPLOY.md) before exposing anything.
- DVC has no remote. `dvc repro` rebuilds the data from the pinned dataset revision instead.

## Layout

`newsops/` pipeline, registry, API and monitoring · `urduclf/` cleaning and baseline code copied from project 2 · `model/` exported production model · `monitoring/` Prometheus and Grafana config · `.github/workflows/ci.yml` lint, tests, image build, smoke tests
