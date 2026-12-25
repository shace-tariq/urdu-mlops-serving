"""Shrink the fine-tuned XLM-R so it runs on a free host (512 MB, 0.1 CPU).

Two steps take it from 1.1 GB to about 110 MB:

1. Trim the vocabulary. Two thirds of XLM-R is an embedding table for 250k tokens in 100
   languages. We keep the tokens seen in the *training* split, plus every token in Arabic
   script. The second part matters: the training data has no alef madda, so everyday words
   such as آج and آپ never occur in it, but visitors type them. The tokenizer is trimmed
   too, so other words are split into smaller known pieces instead of becoming <unk>.
2. Store the weights as 8-bit integers in ONNX format, which needs no PyTorch to run.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable
from pathlib import Path

EMBEDDINGS_FILE = "embeddings.bin"  # kept apart so that no file passes GitHub's 100 MB limit


def is_arabic_script(piece: str) -> bool:
    chars = piece.replace("\u2581", "")  # the marker for "start of a word"
    return bool(chars) and all("\u0600" <= c <= "\u06ff" or "\u0750" <= c <= "\u077f" for c in chars)


def trim_tokenizer(tokenizer_json: dict, train_texts: Iterable[str]) -> tuple[dict, list[int]]:
    """Return the smaller tokenizer and the old ids it keeps, in their new order."""
    from tokenizers import Tokenizer

    spec = json.loads(json.dumps(tokenizer_json))
    spec["truncation"] = spec["padding"] = None
    full = Tokenizer.from_str(json.dumps(spec))
    texts, used = list(train_texts), set()
    for i in range(0, len(texts), 4000):
        for enc in full.encode_batch(texts[i : i + 4000]):
            used.update(enc.ids)

    vocab = spec["model"]["vocab"]
    used.update(token["id"] for token in spec["added_tokens"])
    keep = [
        i for i, (piece, _) in enumerate(vocab)
        if i in used or len(piece.replace("\u2581", "")) <= 1 or is_arabic_script(piece)
    ]
    new_id = {old: new for new, old in enumerate(keep)}
    spec["model"]["vocab"] = [vocab[i] for i in keep]
    spec["model"]["unk_id"] = new_id[spec["model"]["unk_id"]]
    for token in spec["added_tokens"]:
        token["id"] = new_id[token["id"]]
    for token in (spec.get("post_processor") or {}).get("special_tokens", {}).values():
        token["ids"] = [new_id[i] for i in token["ids"]]
    return spec, keep


def trim_embeddings(model, keep: list[int]) -> None:
    import torch

    old = model.get_input_embeddings()
    new = torch.nn.Embedding(len(keep), old.embedding_dim, padding_idx=old.padding_idx)
    new.weight.data = old.weight.data[keep].clone()
    model.set_input_embeddings(new)
    model.config.vocab_size = len(keep)


def export_int8(model, out: Path) -> None:
    import onnx
    import torch
    from onnx.external_data_helper import set_external_data
    from onnxruntime.quantization import QuantType, quantize_dynamic

    ids = torch.tensor([[0, 4, 5, 2]])
    axes = {0: "batch", 1: "tokens"}
    with tempfile.TemporaryDirectory() as tmp:
        fp32, int8 = Path(tmp) / "fp32.onnx", Path(tmp) / "int8.onnx"
        torch.onnx.export(
            model.eval(), (ids, torch.ones_like(ids)), str(fp32),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        quantize_dynamic(
            fp32, int8, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gather"]
        )
        graph = onnx.load(str(int8))
    largest = max(graph.graph.initializer, key=lambda t: len(t.raw_data))
    set_external_data(largest, EMBEDDINGS_FILE)
    onnx.save(graph, str(out / "model.onnx"))
    (out / EMBEDDINGS_FILE).chmod(0o644)  # onnx makes it owner-only, which the image's app user can't read


def shrink(source: str | Path, out: Path, train_texts: Iterable[str]) -> list[str]:
    """Write model.onnx, embeddings.bin and tokenizer.json. Returns the model's own label order.

    `source` is a folder from save_pretrained or a Hugging Face model id.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source, attn_implementation="eager")
    spec, keep = trim_tokenizer(json.loads(tokenizer.backend_tokenizer.to_str()), train_texts)
    trim_embeddings(model, keep)
    (out / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    export_int8(model, out)
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"vocabulary {len(tokenizer):,} -> {len(keep):,}, {size:.0f} MB")
    return [model.config.id2label[i] for i in range(model.config.num_labels)]
