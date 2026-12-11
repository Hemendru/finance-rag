"""Local in-process vector storage fallback for environments blocked from loading gRPC."""
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import settings


@dataclass
class SparseVector:
    indices: list[int]
    values: list[float]


@dataclass
class PointStruct:
    id: str
    vector: dict
    payload: dict


class _Models:
    PointStruct = PointStruct
    SparseVector = SparseVector


qm = _Models()
_LOCK = threading.Lock()


def _store_path() -> Path:
    path = settings.data_dir / "vector_store.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _read_points() -> dict:
    path = _store_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _write_points(points: dict) -> None:
    _store_path().write_text(json.dumps(points, ensure_ascii=False), encoding="utf-8")


def ensure_collection() -> None:
    _store_path()


def upsert(points: list[PointStruct]) -> None:
    with _LOCK:
        stored = _read_points()
        for point in points:
            vector = dict(point.vector)
            bm25 = vector.get("bm25")
            if isinstance(bm25, SparseVector):
                vector["bm25"] = {"indices": bm25.indices, "values": bm25.values}
            stored[str(point.id)] = {
                "id": str(point.id),
                "vector": vector,
                "payload": point.payload,
            }
        _write_points(stored)


def build_filter(filters: dict) -> dict:
    return filters or {}


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _matches(payload: dict, filters: dict) -> bool:
    for key, value in filters.items():
        if value in (None, "", []):
            continue
        actual = payload.get(key)
        values = value if isinstance(value, list) else [value]
        if actual not in values:
            return False
    return True


def hybrid_search(dense: list[float], sparse: tuple[list[int], list[float]],
                  filters: dict, limit: int) -> list[dict]:
    with _LOCK:
        stored = _read_points()

    filtered = []
    for point_id, point in stored.items():
        payload = point["payload"]
        if _matches(payload, filters):
            filtered.append((point_id, point))

    if not filtered:
        return []

    # Reciprocal rank fusion makes dense semantic similarity and lexical BM25
    # independent of scale while preserving both retrieval signals.
    dense_ranked = []
    for point_id, point in filtered:
        dense_ranked.append((_cosine(dense, point["vector"].get("dense", [])), point_id))
    dense_ranked.sort(key=lambda item: item[0], reverse=True)

    n_docs = len(filtered)
    df: dict[int, int] = {}
    lengths: dict[str, int] = {}
    for point_id, point in filtered:
        bm25 = point["vector"].get("bm25", {})
        indices = bm25.get("indices", [])
        lengths[point_id] = sum(bm25.get("values", []))
        for index in set(indices):
            df[index] = df.get(index, 0) + 1

    avg_len = sum(lengths.values()) / n_docs if n_docs else 1.0
    k1, b = 1.2, 0.75
    query_lookup = dict(zip(sparse[0], sparse[1]))
    bm25_ranked = []
    for point_id, point in filtered:
        bm25 = point["vector"].get("bm25", {})
        term_values = dict(zip(bm25.get("indices", []), bm25.get("values", [])))
        score = 0.0
        for index, query_tf in query_lookup.items():
            tf = term_values.get(index, 0.0)
            if tf <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df.get(index, 0) + 0.5) / (df.get(index, 0) + 0.5))
            norm = 1.0 - b + b * lengths[point_id] / max(avg_len, 1e-9)
            score += idf * (tf * (k1 + 1.0)) / (tf + k1 * norm) * (1.0 + math.log1p(query_tf))
        bm25_ranked.append((score, point_id))
    bm25_ranked.sort(key=lambda item: item[0], reverse=True)

    rrf: dict[str, float] = {}
    for rank, (_, point_id) in enumerate(dense_ranked, 1):
        rrf[point_id] = rrf.get(point_id, 0.0) + 1.0 / (60.0 + rank)
    for rank, (_, point_id) in enumerate(bm25_ranked, 1):
        rrf[point_id] = rrf.get(point_id, 0.0) + 1.0 / (60.0 + rank)

    ranked = sorted(rrf, key=lambda point_id: rrf[point_id], reverse=True)[:limit]
    dense_scores = {point_id: score for score, point_id in dense_ranked}
    return [{"id": point_id, "score": rrf[point_id] + 0.00001 * dense_scores.get(point_id, 0.0),
             **stored[point_id]["payload"]}
            for point_id in ranked]


def get_point(point_id: str) -> Optional[dict]:
    point = _read_points().get(str(point_id))
    if not point:
        return None
    return {"id": str(point["id"]), **point["payload"]}


def delete_document(doc_id: str) -> None:
    with _LOCK:
        stored = _read_points()
        stored = {
            point_id: point for point_id, point in stored.items()
            if point["payload"].get("doc_id") != doc_id
        }
        _write_points(stored)
