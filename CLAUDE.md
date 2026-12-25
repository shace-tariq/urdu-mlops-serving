# mlops-urdu-serving

MLOps lifecycle around project 2's Urdu news classifier. Portfolio project 4 of 5; project 5 calls `POST /predict`.

## Layout
- `newsops/data.py` DVC stages fetch + prepare · `train.py` tracked training · `register_transformer.py` registers the fine-tuned model
- `newsops/pyfunc_model.py` the one model interface (sklearn, onnx or transformers backend) · `bundle.py` writes and logs it
- `newsops/shrink.py` cuts the fine-tuned model to about 110 MB of int8 ONNX for the free host
- `newsops/registry.py` promote (gate), rollback, export to `model/`, bootstrap an empty registry
- `newsops/api.py` FastAPI, hot-swaps when the `production` alias moves · `monitor.py` metrics, drift window, log · `profile.py` PSI
- `newsops/static/index.html` home page at `/`, plain HTML and JS. Its accuracy figure is typed in: update it when a new model ships
- `urduclf/` copied unchanged from project 2: edit it there, not here
- `model/` production model exported from the registry; generated, never edit by hand

## Commands
- `pytest -q` · `ruff check .` · `dvc repro`
- `docker compose up --build` then `python scripts/smoke_test.py` and `python scripts/simulate_traffic.py`

## Rules
- Compare on validation macro-F1. Only `promote` scores the test split.
- `/predict` fields are a contract with project 5: label, confidence, scores, in_scope, model{name, version}.
- A pickled model needs the scikit-learn version it was trained with: after changing pins, retrain and export.
- One uvicorn worker per container (the drift window is in memory).
