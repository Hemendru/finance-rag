"""
OFFLINE EVALUATION  (python -m app.evaluation.run_eval --dataset custom --path datasets/sample.jsonl)

Dataset row (JSONL): {"question", "ground_truth", "doc_name"?, "gold_pages"?: [int], "gold_evidence"?: "text"}
Datasets: custom JSONL (convert FinQA / TAT-QA into this shape) or FinanceBench from Hugging Face.
Metrics : Recall@K, MRR | Exact Match, F1, BLEU | numerical accuracy | RAGAS faithfulness + context precision
"""
import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

from ..config import settings
from ..pipelines.query_pipeline import run_query


def load_rows(name: str, path: str | None, limit: int | None) -> list[dict]:
    if name == "financebench":
        from datasets import load_dataset
        ds = load_dataset("PatronusAI/financebench", split="train")
        rows = []
        for r in ds:
            ev = (r.get("evidence") or [{}])[0]
            rows.append({"question": r["question"], "ground_truth": r["answer"],
                         "doc_name": r.get("doc_name"),
                         "gold_pages": [ev.get("evidence_page_num")] if ev.get("evidence_page_num") is not None else [],
                         "gold_evidence": ev.get("evidence_text", "")})
    else:
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9.% ]", "", str(s).lower()).strip()


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def numbers(s: str) -> list[float]:
    out = []
    for m in re.findall(r"-?\d[\d,]*\.?\d*", s):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def numeric_correct(pred: str, gold: str, tol: float = 0.01) -> bool | None:
    g = numbers(gold)
    if not g:
        return None
    return any(abs(p - g[0]) <= tol * max(1, abs(g[0])) for p in numbers(pred))


def hit_rank(evidence: list[dict], row: dict) -> int | None:
    snippet = norm(row.get("gold_evidence", ""))[:80]
    for i, e in enumerate(evidence, 1):
        if snippet and snippet in norm(e["text"]):
            return i
        if row.get("gold_pages") and e["page"] in row["gold_pages"]:
            return i
    return None


def context_is_relevant(evidence: dict, row: dict) -> bool:
    snippet = norm(row.get("gold_evidence", ""))[:80]
    if snippet and snippet in norm(evidence["text"]):
        return True
    gold_pages = row.get("gold_pages") or []
    return bool(gold_pages and evidence["page"] in gold_pages)


def retrieval_metrics(evidence: list[dict], row: dict) -> dict:
    relevant = [context_is_relevant(e, row) for e in evidence]
    rank = next((i for i, hit in enumerate(relevant, 1) if hit), None)
    return {
        "hit": 1.0 if rank else 0.0,
        "reciprocal_rank": 1.0 / rank if rank else 0.0,
        "precision": sum(relevant) / len(relevant) if relevant else 0.0,
        "recall": 1.0 if rank else 0.0,
        "relevance": sum(relevant) / len(relevant) if relevant else 0.0,
        "ndcg": (1.0 / math.log2(rank + 1)) if rank else 0.0,
    }


def ragas_scores(records: list[dict]) -> dict:
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference
        ds = EvaluationDataset(samples=[SingleTurnSample(
            user_input=r["question"], response=r["answer"],
            retrieved_contexts=r["contexts"], reference=r["ground_truth"]) for r in records])
        df = evaluate(ds, metrics=[Faithfulness(), LLMContextPrecisionWithReference()]).to_pandas()
        skip = {"user_input", "response", "retrieved_contexts", "reference"}
        return {c: float(df[c].mean()) for c in df.columns if c not in skip}
    except Exception as e:
        return {"ragas_error": str(e)[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="custom", choices=["custom", "financebench"])
    ap.add_argument("--path", default="datasets/sample.jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--skip-ragas", action="store_true")
    a = ap.parse_args()

    from sacrebleu import sentence_bleu
    recs, rr, rec_hits, em, f1s, bleu, num = [], [], [], [], [], [], []
    precision_scores, relevance_scores, ndcgs = [], [], []
    token_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for row in load_rows(a.dataset, a.path, a.limit):
        out = run_query(row["question"])
        ans, gold = out["answer"], str(row["ground_truth"])
        if row.get("gold_pages") or row.get("gold_evidence"):
            metric = retrieval_metrics(out["evidence"], row)
            rec_hits.append(metric["hit"]); rr.append(metric["reciprocal_rank"])
            precision_scores.append(metric["precision"])
            relevance_scores.append(metric["relevance"])
            ndcgs.append(metric["ndcg"])
        em.append(float(norm(ans) == norm(gold))); f1s.append(f1(ans, gold))
        bleu.append(sentence_bleu(ans, [gold]).score)
        nc = numeric_correct(ans, gold)
        if nc is not None:
            num.append(float(nc))
        usage = out.get("token_usage") or {}
        for key in token_totals:
            token_totals[key] += int(usage.get(key, 0) or 0)
        recs.append({"question": row["question"], "answer": ans, "ground_truth": gold,
                     "contexts": [e["text"] for e in out["evidence"]],
                     "token_usage": usage})
        print(f"- {row['question'][:70]!r} -> {ans[:60]!r}")

    avg = lambda xs: round(st.mean(xs), 4) if xs else None
    report = {
        f"ContextRecall@{settings.top_k}": avg(rec_hits),
        f"ContextPrecision@{settings.top_k}": avg(precision_scores),
        f"ContextRelevance@{settings.top_k}": avg(relevance_scores),
        f"HitRate@{settings.top_k}": avg(rec_hits),
        "MRR": avg(rr), "NDCG": avg(ndcgs),
        "ExactMatch": avg(em), "F1": avg(f1s), "BLEU": avg(bleu),
        "NumericalAccuracy": avg(num), "TokenUsage": token_totals,
        "n": len(recs),
    }
    if not a.skip_ragas and recs:
        report.update(ragas_scores(recs))
    print("\n=== Evaluation report ===")
    for k, v in report.items():
        print(f"{k:>22}: {v}")
    out_dir = settings.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "last_report.json").write_text(json.dumps({"report": report, "records": recs}, indent=2))


if __name__ == "__main__":
    main()
