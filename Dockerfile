# API image. The exported production model is baked in, so the image also runs on its own
# (docker run, Render, a Docker Space). In compose, MODEL_URI points at the registry instead.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Set to requirements-transformers.txt to serve the fine-tuned model (adds PyTorch).
ARG REQUIREMENTS=requirements-serve.txt
COPY requirements-serve.txt requirements-transformers.txt ./
RUN pip install --no-cache-dir -r ${REQUIREMENTS}

COPY urduclf ./urduclf
COPY newsops ./newsops
COPY model ./model
RUN mkdir logs && chown app logs

USER app
# MALLOC_ARENA_MAX: keeps freed memory from piling up per thread on a 512 MB host
ENV MALLOC_ARENA_MAX=2 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true MODEL_URI=/app/model PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=5 \
  CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
# One worker: the drift window is in memory. $PORT is set by hosts such as Render.
CMD ["sh", "-c", "exec uvicorn newsops.api:app --host 0.0.0.0 --port ${PORT}"]
