"""The one model interface that everything else uses: raw texts in, class probabilities out.

MLflow stores this file with each model version (models from code). A bundle folder
holds the weights plus `bundle.json`, whose `kind` picks the backend:

    sklearn       model.joblib            TF-IDF + logistic regression
    transformers  hf/ (save_pretrained)   the fine-tuned XLM-R from project 2
    onnx          model.onnx              the same model, shrunk for a small CPU (newsops/shrink.py)

So the fine-tuned model is a new registry version, not an API change.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from urduclf.clean import normalize


class SklearnBackend:
    def __init__(self, bundle: Path, info: dict):
        import joblib

        self.model = joblib.load(bundle / "model.joblib")
        order = list(self.model.classes_)
        self.columns = [order.index(name) for name in info["labels"]]

    def __call__(self, texts):
        return self.model.predict_proba(texts)[:, self.columns]


class TransformersBackend:
    BATCH = 16

    def __init__(self, bundle: Path, info: dict):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(bundle / "hf")
        self.model = AutoModelForSequenceClassification.from_pretrained(bundle / "hf").eval().to(self.device)
        self.max_length = info.get("max_length", 512)
        by_name = {name: int(i) for i, name in self.model.config.id2label.items()}
        self.columns = [by_name[name] for name in info["labels"]]

    def __call__(self, texts):
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), self.BATCH):
                enc = self.tokenizer(
                    texts[i : i + self.BATCH],
                    truncation=True, max_length=self.max_length, padding=True, return_tensors="pt",
                ).to(self.device)
                out.append(self.model(**enc).logits.float().softmax(-1).cpu())
        return self.torch.cat(out).numpy()[:, self.columns]


class OnnxBackend:
    """8-bit weights and ONNX Runtime, without PyTorch. Set up for little memory, not for throughput."""

    def __init__(self, bundle: Path, info: dict):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
        self.tokenizer.enable_truncation(info["max_length"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(bundle / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.columns = [info["model_labels"].index(name) for name in info["labels"]]
        # Texts run one at a time, across all requests: no padding, and memory stays flat under load.
        # Set ONNX_THREADS to score a whole split faster.
        self.pool = ThreadPoolExecutor(int(os.environ.get("ONNX_THREADS", "1")))

    def _one(self, text):
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()

    def __call__(self, texts):
        return np.array(list(self.pool.map(self._one, texts)))[:, self.columns]


BACKENDS = {"sklearn": SklearnBackend, "transformers": TransformersBackend, "onnx": OnnxBackend}


class NewsClassifier(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        bundle = Path(context.artifacts["bundle"])
        self.info = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
        self.profile = json.loads((bundle / "reference.json").read_text(encoding="utf-8"))
        self.backend = BACKENDS[self.info["kind"]](bundle, self.info)

    def predict(self, context, model_input, params=None):
        texts = model_input["text"] if isinstance(model_input, pd.DataFrame) else model_input
        return pd.DataFrame(self.backend([normalize(t) for t in texts]), columns=self.info["labels"])


mlflow.models.set_model(NewsClassifier())
