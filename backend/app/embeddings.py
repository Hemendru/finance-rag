"""BGE dense embeddings + BM25 sparse vectors (fastembed). Models load lazily."""
from functools import lru_cache
import hashlib
import math
import re

from .config import settings

FAST_DIM = 256
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _dense():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embed_model)


@lru_cache(maxsize=1)
def _sparse():
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding(model_name=settings.sparse_model)


def _fast_vector(text: str) -> list[float]:
    vector = [0.0] * FAST_DIM
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "little") % FAST_DIM
        sign = 1.0 if digest[2] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def dense_dim() -> int:
    return FAST_DIM


def embed_dense(texts: list[str]) -> list[list[float]]:
    return [_fast_vector(text) for text in texts]


def embed_dense_query(query: str) -> list[float]:
    return _fast_vector(BGE_QUERY_PREFIX + query)


def embed_sparse(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    result = []
    for text in texts:
        scores = {}
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            index = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16)
            scores[index] = scores.get(index, 0.0) + 1.0
        indices = sorted(scores)
        result.append((indices, [scores[index] for index in indices]))
    return result


def embed_sparse_query(query: str) -> tuple[list[int], list[float]]:
    vectors = embed_sparse([query])
    return vectors[0]
