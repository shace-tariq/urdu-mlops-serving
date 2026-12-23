"""The fine-tuned model must drop in. Uses a tiny random XLM-R, so scores mean nothing."""

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from fastapi.testclient import TestClient  # noqa: E402

from newsops import registry  # noqa: E402
from newsops.api import create_app  # noqa: E402
from newsops.register_transformer import register  # noqa: E402
from newsops.settings import MODEL_NAME, PRODUCTION, ServeSettings  # noqa: E402
from tests.test_api import SPORTS, _wait  # noqa: E402


def test_transformer_is_just_another_version(mlflow_tmp, toy):
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = sorted({w for t in toy["text"] for w in t.split()})
    vocab = {w: i for i, w in enumerate(["<s>", "<pad>", "</s>", "<unk>", *words])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>")
    names = ["sports", "business", "science_tech"]  # not alphabetical on purpose
    config = transformers.XLMRobertaConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        max_position_embeddings=66, id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
    )
    hf = mlflow_tmp / "hf"
    transformers.XLMRobertaForSequenceClassification(config).save_pretrained(hf)
    tok.save_pretrained(hf)

    version = register(hf, toy, max_length=32)
    registry.client().set_registered_model_alias(MODEL_NAME, PRODUCTION, version)
    with TestClient(create_app(ServeSettings(refresh_seconds=0.1))) as c:
        _wait(c)
        body = c.post("/predict", json={"text": SPORTS}).json()
    assert list(body["scores"]) == sorted(names)
    assert abs(sum(body["scores"].values()) - 1) < 1e-4
