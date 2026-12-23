FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow==3.19.0
RUN useradd --create-home --uid 1000 mlflow && mkdir /data && chown mlflow /data
USER mlflow
# Its background job workers (LLM evaluation) are not used here and take over 1 GB of memory.
ENV MLFLOW_DISABLE_TELEMETRY=true MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
VOLUME /data
EXPOSE 5000
# allowed-hosts: MLflow rejects unknown Host headers; inside compose it is reached as "mlflow".
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "1", \
     "--backend-store-uri", "sqlite:////data/mlflow.db", "--artifacts-destination", "/data/artifacts", \
     "--allowed-hosts", "mlflow:5000,localhost:*,127.0.0.1:*"]
