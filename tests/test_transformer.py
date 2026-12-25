"""The fine-tuned model must drop in, full size or shrunk. Uses a tiny random XLM-R, so scores mean nothing."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnx")
transformers = pytest.importorskip("transformers")

from fastapi.testclient import TestClient  # noqa: E402

from newsops import registry  # noqa: E402
from newsops.api import create_app  # noqa: E402
from newsops.pyfunc_model import OnnxBackend, TransformersBackend  # noqa: E402
from newsops.register_transformer import register  # noqa: E402
from newsops.settings import MODEL_NAME, PRODUCTION, ServeSettings  # noqa: E402
from newsops.shrink import shrink  # noqa: E402
from tests.test_api import SPORTS, _wait  # noqa: E402

NAMES = ["sports", "business", "science_tech"]  # not alphabetical on purpose
UNSEEN_URDU, UNSEEN_LATIN = "\u2581آج", "\u2581hello"


@pytest.fixture
def hf(tmp_path, toy):
    """A save_pretrained folder with an XLM-R style tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    words = sorted({"\u2581" + w for t in toy["text"] for w in t.split()})
    chars = sorted({c for w in words for c in w})
    pieces = ["<s>", "<pad>", "</s>", "<unk>", UNSEEN_LATIN, UNSEEN_URDU, *words, *(c for c in chars if c not in words)]
    raw = Tokenizer(models.Unigram([(p, 0.0 if i < 4 else -float(1 + i % 7)) for i, p in enumerate(pieces)], unk_id=3))
    raw.pre_tokenizer = pre_tokenizers.Metaspace()
    raw.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", pair="<s> $A </s> $B </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )
    config = transformers.XLMRobertaConfig(
        vocab_size=len(pieces), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=66, id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)},
    )
    out = tmp_path / "hf-model" / "hf"
    transformers.XLMRobertaForSequenceClassification(config).save_pretrained(out)
    tok.save_pretrained(out)
    return out


def test_shrunk_model_agrees_and_keeps_urdu_words_missing_from_training(hf, toy, tmp_path):
    out = tmp_path / "small"
    info = {"labels": sorted(NAMES), "model_labels": shrink(hf, out, toy["text"]), "max_length": 32}
    vocab = [p for p, _ in json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]]
    assert UNSEEN_URDU in vocab and UNSEEN_LATIN not in vocab

    texts = [*toy["text"][:5], "آج کرکٹ میچ"]
    full = TransformersBackend(hf.parent, info)(texts)
    assert np.abs(full - OnnxBackend(out, info)(texts)).max() < 0.02  # 8-bit rounding only


@pytest.mark.parametrize("small", [True, False])
def test_transformer_is_just_another_version(hf, mlflow_tmp, toy, small):
    version = register(hf, toy, max_length=32, train_texts=toy["text"] if small else None)
    registry.client().set_registered_model_alias(MODEL_NAME, PRODUCTION, version)
    with TestClient(create_app(ServeSettings(refresh_seconds=0.1))) as c:
        _wait(c)
        body = c.post("/predict", json={"text": SPORTS}).json()
    assert list(body["scores"]) == sorted(NAMES)
    assert abs(sum(body["scores"].values()) - 1) < 1e-4
