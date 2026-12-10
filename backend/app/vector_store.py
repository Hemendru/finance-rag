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
    sparse_lookup = dict(zip(sparse[0], sparse[1]))
    candidates = []
    for point_id, point in stored.items():
        payload = point["payload"]
        if not _matches(payload, filters):
            continue
        dense_score = _cosine(dense, point["vector"].get("dense", []))
        bm25 = point["vector"].get("bm25", {})
        sparse_score = sum(
            sparse_lookup.get(index, 0.0) * value
            for index, value in zip(bm25.get("indices", []), bm25.get("values", []))
        )
        candidates.append((dense_score + sparse_score, point_id, payload))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [{"id": point_id, "score": score, **payload}
            for score, point_id, payload in candidates[:limit]]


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
