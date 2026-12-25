# Deploy the API

Only the API is deployed. The image has the production model baked in, so it needs no MLflow, database or secrets. In a container limited to 512 MB and 0.1 CPU (Render's free size) it used about 260 MB, was ready after about a minute, and then answered in under 0.1 s.

## Before you start

To ship a newer model: `python -m newsops.registry promote`, then `python -m newsops.registry export`, then commit `model/`.

The shrunk fine-tuned model fits the same size: about 340 MB, 0.2 s for a headline and about 1 s for a full article. The full PyTorch version does not fit.

## Option A: Render

1. In Render choose **New > Blueprint** and pick `shace-tariq/urdu-mlops-serving`. It reads `render.yaml` (Docker, free plan, health check on `/health`).
2. When it is live, check it: `python scripts/smoke_test.py https://<your-service>.onrender.com`

Render's free services [sleep after 15 minutes without traffic](https://render.com/docs/free) and take about a minute to wake up, plus the model load. Anything that calls the API should wait for `/health` or retry for up to two minutes.

## Option B: Hugging Face Docker Space (paid)

Hugging Face now [asks for a paid plan](https://huggingface.co/docs/hub/en/spaces-overview) to create a Docker Space, so Render is the free choice.

1. Create a Space with the **Docker** SDK.
2. Put this block at the very top of the Space's `README.md`:

   ```yaml
   ---
   title: Urdu news classifier API
   emoji: 📰
   colorFrom: green
   colorTo: blue
   sdk: docker
   app_port: 8000
   ---
   ```

3. Push the repo to the Space. `model/artifacts/bundle/model.joblib` is about 9 MB, so track it with Git LFS there (`git lfs track "*.joblib"`), because the Hub wants large binaries in LFS.
4. Check it: `python scripts/smoke_test.py https://<user>-<space>.hf.space`

## After a deploy

- `/docs` is the page to link from the portfolio.
- `/metrics` and `/drift` are public too. They show counts and model scores, never texts.
- There is no login or rate limit. That is fine for a demo; put a proxy with a key in front for anything more.
- Prometheus and Grafana stay local. To watch the deployed API, change the target in `monitoring/prometheus.yml` to its hostname with `scheme: https`. This also keeps a free service awake while it runs.
