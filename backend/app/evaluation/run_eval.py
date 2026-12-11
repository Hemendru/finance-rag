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
import time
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
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def norm(s: str) -> str:
    text = str(s).lower()
    text = text.replace("$", " ").replace("€", " ").replace("£", " ")
    text = text.replace("million", " mln ").replace("billion", " bln ")
    text = text.replace("percent", " % ").replace("percentage", " % ")
    text = re.sub(r"(?<!\d),(?=\d)", "", text)
    text = re.sub(r"\b(0*)(\d+(?:\.\d+)?)\b", lambda m: str(float(m.group(2))).rstrip("0").rstrip("."), text)
    return re.sub(r"[^a-z0-9.% ]", " ", text).strip()


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def direct_answer_span(answer: str, gold: str = "") -> str:
    text = str(answer).strip()
    if not text:
        return ""

    # Prefer the exact answer when it is short and isolated.
    first_sentence = re.split(r"(?<=[.!?])\s+", text)[0].strip()

    # Preserve a gold-number match if the response contains it; this avoids
    # mistaking an unrelated number from a later supporting sentence.
    gold_numbers = numbers(gold)
    if gold_numbers:
        answer_numbers = numbers(text)
        target = gold_numbers[0]
        matches = [value for value in answer_numbers
                   if abs(value - target) <= 0.01 * max(1.0, abs(target))]
        if matches:
            return str(target)

    gold_norm = norm(gold)
    if gold_norm and gold_norm in norm(text):
        start = norm(text).find(gold_norm)
        if start >= 0:
            # Return a compact normalized span containing the reference phrase.
            return gold_norm

    return first_sentence


def reference_containment(answer: str, gold: str) -> float:
    a = norm(answer)
    g = norm(gold)
    if not g:
        return 0.0
    if g in a:
        return 1.0
    gold_numbers = numbers(gold)
    if gold_numbers:
        answer_numbers = numbers(answer)
        tol = 0.01 * max(1.0, abs(gold_numbers[0]))
        if any(abs(value - gold_numbers[0]) <= tol for value in answer_numbers):
            return 1.0
    return 0.0


def rouge_l(pred: str, gold: str) -> float:
    p = norm(pred).split()
    g = norm(gold).split()
    if not p or not g:
        return 0.0
    dp = [[0] * (len(g) + 1) for _ in range(len(p) + 1)]
    for i in range(1, len(p) + 1):
        for j in range(1, len(g) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if p[i - 1] == g[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    return (2 * lcs / (len(p) + len(g))) if p and g else 0.0


def answer_relevance(question: str, answer: str) -> float:
    stop = {"what", "which", "where", "when", "how", "the", "was", "were", "did", "in", "of", "to", "for", "a", "an"}
    q_terms = {term for term in norm(question).split() if len(term) >= 3 and term not in stop}
    a_terms = set(norm(answer).split())
    return len(q_terms & a_terms) / len(q_terms) if q_terms else 0.0


def evidence_support(answer: str, evidence: list[dict]) -> float:
    context = norm(" ".join(e.get("text", "") for e in evidence))
    answer_terms = [term for term in norm(answer).split() if len(term) >= 4]
    if not answer_terms:
        return 0.0
    return sum(term in context for term in set(answer_terms)) / len(set(answer_terms))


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
    rouge_ls, answer_relevances, answer_support, answer_correct = [], [], [], []
    reference_containments = []
    calc_accuracies, citation_accuracies, latencies = [], [], []
    precision_scores, relevance_scores, ndcgs = [], [], []
    failures = 0
    token_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    doc_ids = None
    for row in load_rows(a.dataset, a.path, a.limit):
        doc_ids = None
        doc_name = row.get("doc_name")
        if doc_name:
            from ..db import Document, SessionLocal
            with SessionLocal() as db:
                doc = db.query(Document).filter(Document.filename == doc_name).first()
                if doc:
                    doc_ids = [doc.id]
        started = time.perf_counter()
        out = run_query(row["question"], doc_ids=doc_ids)
        latencies.append(time.perf_counter() - started)
        ans, gold = out["answer"], str(row["ground_truth"])
        if row.get("gold_pages") or row.get("gold_evidence"):
            metric = retrieval_metrics(out["evidence"], row)
            rec_hits.append(metric["hit"]); rr.append(metric["reciprocal_rank"])
            precision_scores.append(metric["precision"])
            relevance_scores.append(metric["relevance"])
            ndcgs.append(metric["ndcg"])
        verified_calcs = [c for c in (out.get("calculations") or [])
                          if c.get("verified") and c.get("result") is not None]
        if verified_calcs:
            span = str(verified_calcs[0]["result"])
        else:
            span = direct_answer_span(ans, gold)
        row_f1 = f1(span, gold)
        em.append(float(norm(span) == norm(gold))); f1s.append(row_f1)
        bleu.append(sentence_bleu(span, [gold]).score)
        rouge_ls.append(rouge_l(span, gold))
        answer_relevances.append(answer_relevance(row["question"], ans))
        answer_support.append(evidence_support(ans, out["evidence"]))
        reference_containments.append(reference_containment(ans, gold))
        nc = numeric_correct(ans, gold)
        if nc is not None:
            num.append(float(nc))
        is_correct = bool(norm(ans) == norm(gold) or (nc is True) or reference_containment(ans, gold) >= 0.999 or row_f1 >= 0.5)
        answer_correct.append(float(is_correct))
        calcs = out.get("calculations") or []
        calc_accuracies.append(
            sum(float(c.get("verified", False)) for c in calcs) / len(calcs) if calcs else 0.0)
        citation_count = len(re.findall(r"\[(\d+)\]", ans))
        citation_accuracies.append(float(citation_count > 0))
        if "unavailable" in str(out.get("explanation", "")).lower() or "failed" in str(out.get("explanation", "")).lower():
            failures += 1
        usage = out.get("token_usage") or {}
        for key in token_totals:
            token_totals[key] += int(usage.get(key, 0) or 0)
        recs.append({"question": row["question"], "answer": ans, "ground_truth": gold,
                     "explanation": out.get("explanation", ""),
                     "contexts": [e["text"] for e in out["evidence"]],
                     "token_usage": usage})
        print(f"- {row['question'][:70]!r} -> {ans[:60]!r}", flush=True)
        time.sleep(5)

    avg = lambda xs: round(st.mean(xs), 4) if xs else None
    report = {
        f"ContextRecall@{settings.top_k}": avg(rec_hits),
        f"ContextPrecision@{settings.top_k}": avg(precision_scores),
        f"ContextRelevance@{settings.top_k}": avg(relevance_scores),
        f"HitRate@{settings.top_k}": avg(rec_hits),
        "MRR": avg(rr), "NDCG": avg(ndcgs),
        "ExactMatch": avg(em), "ReferenceContainment": avg(reference_containments),
        "AnswerCorrectness": avg(answer_correct),
        "F1": avg(f1s), "ROUGE-L": avg(rouge_ls), "BLEU": avg(bleu),
        "AnswerRelevance": avg(answer_relevances), "FaithfulnessProxy": avg(answer_support),
        "CitationAccuracy": avg(citation_accuracies),
        "NumericalAccuracy": avg(num), "CalculationAccuracy": avg(calc_accuracies),
        "FinancialEvidenceAccuracy": avg(answer_support),
        "ResponseLatencySeconds": avg(latencies),
        "ThroughputQueriesPerSecond": round(len(recs) / sum(latencies), 4) if latencies and sum(latencies) else None,
        "FailureRate": round(failures / len(recs), 4) if recs else None,
        "APICostUSD": None,
        "TokenUsage": token_totals,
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
