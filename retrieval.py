"""Local MiniLM embeddings, lexical similarity and reciprocal rank fusion."""

from functools import lru_cache

import numpy as np
import onnxruntime as ort
from assets import asset
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"
BASE = f"https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/{REVISION}/"


class Encoder:
    def __init__(self):
        tokens = asset(
            BASE + "tokenizer.json",
            "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
        )
        weights = asset(
            BASE + "onnx/model_quantized.onnx",
            "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
        )
        self.tokenizer = Tokenizer.from_file(str(tokens))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(weights), opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str], batch_size=32):
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer.encode_batch(texts[i : i + batch_size])
            ids = np.asarray([t.ids for t in batch], dtype=np.int64)
            mask = np.asarray([t.attention_mask for t in batch], dtype=np.int64)
            h = self.model.run(
                None,
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            weighted = (h * mask[:, :, None]).sum(axis=1) / mask.sum(
                axis=1, keepdims=True
            )
            vectors.append(
                weighted
                / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-12)
            )
        return np.vstack(vectors)


@lru_cache(maxsize=1)
def encoder():
    return Encoder()


def ordering(scores):
    """Stable ordering by decreasing score, preserving sorted source IDs on ties."""
    return np.argsort(-scores, axis=1, kind="stable")


def similarities(docs, queries):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    index = vec.fit_transform(docs)
    lexical = (vec.transform(queries) @ index.T).toarray()
    embeddings = encoder().encode(docs)
    semantic = encoder().encode(queries) @ embeddings.T
    fused = np.zeros_like(lexical)
    for scores in [lexical, semantic]:
        ranks = np.argsort(ordering(scores), axis=1) + 1
        # A document with no lexical overlap gets no arbitrary ID-based vote.
        fused += np.where(scores > 0, 1 / (60 + ranks), 0.0)
    return {"tfidf": lexical, "minilm": semantic, "rrf": fused}


def rank_evidence(query, eligible):
    if not eligible:
        return []
    docs = sorted(eligible, key=lambda x: x["id"])
    scores = similarities([d["text"] for d in docs], [query])
    return [
        {
            "id": docs[i]["id"],
            **{m: round(float(s[0, i]), 6) for m, s in scores.items()},
        }
        for i in ordering(scores["rrf"])[0]
    ]
