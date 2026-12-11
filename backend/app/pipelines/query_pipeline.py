"""
QUERY PIPELINE -> retrieval -> rerank -> evidence -> numerical reasoning -> LLM -> grounded answer
  1. Query understanding (rules, optional LLM rewrite)
  2. Query embedding (BGE dense + BM25 sparse)
  3. Metadata filter (company / year / section / type)
"""
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

from sqlalchemy import select

from ..config import settings
from ..db import Document, SessionLocal
from ..embeddings import embed_dense_query, embed_sparse_query
from ..llm import get_llm
from ..reasoning.numerical import run_numerical_reasoning
from ..vector_store import hybrid_search

log = logging.getLogger("query_pipeline")

NUMERIC_RE = re.compile(
    r"\b(growth|increase|decrease|change|ratio|margin|percent|percentage|total|average|"
    r"difference|compare|how much|yoy|cagr|rate|per share|eps|roe|roa)\b|%", re.I)
SECTION_HINTS = [
    ("risk_factors", r"risk factors?"),
    ("mdna", r"md&a|management'?s? discussion"),
    ("financial_statements", r"balance sheet|income statement|cash flow statement|statements? of operations"),
    ("notes", r"notes? to (the )?(consolidated )?financial"),
]


@dataclass
class QueryPlan:
    question: str
    search_text: str
    years: list[int] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    section_group: Optional[str] = None
    type: Optional[str] = None
    numeric: bool = False
    intent: str = "fact_lookup"
    expanded_queries: list[str] = field(default_factory=list)
    filename_doc_ids: list[str] = field(default_factory=list)

    def filters(self, doc_ids: Optional[list[str]] = None) -> dict:
        return {"doc_id": doc_ids, "company_norm": self.companies, "year": self.years,
                "section_group": self.section_group, "type": self.type}


def _known_companies() -> list[str]:
    with SessionLocal() as db:
        rows = db.execute(select(Document.company).where(Document.status == "ready")).scalars()
        return sorted({(c or "").lower() for c in rows if c})


def _known_documents() -> list[dict]:
    with SessionLocal() as db:
        rows = db.execute(select(Document).where(Document.status == "ready")).scalars()
        return [{"id": d.id, "filename": d.filename or "", "company": d.company or "", "year": d.year}
                for d in rows]


# ---- 1. understanding
def understand_query(question: str) -> QueryPlan:
    q = question.lower()
    plan = QueryPlan(question=question, search_text=question)
    plan.years = sorted({int(y) for y in re.findall(r"\b(?:fy\s?)?(20[0-3]\d|199\d)\b", q)})
    plan.companies = [c for c in _known_companies()
                      if c in q or (len(c.split()[0]) > 3 and c.split()[0] in q)]
    for group, pat in SECTION_HINTS:
        if re.search(pat, q):
            plan.section_group = group
            break
    if re.search(r"\b(in|from) the table\b|\btable\b", q):
        plan.type = "table"
    elif re.search(r"\b(chart|graph|figure)\b", q):
        plan.type = "chart"
    plan.numeric = bool(NUMERIC_RE.search(q))

    if re.search(r"\b(compare|comparison|versus|\bvs\b|difference|between)\b", q):
        plan.intent = "comparison"
    elif re.search(r"\b(summar(y|ise|ize)|overview|main points?|key risks?)\b", q):
        plan.intent = "summary"
    elif re.search(r"\b(trend|over time|over the years|from .* to|year over year|yoy)\b", q):
        plan.intent = "trend"

    normalized = re.sub(r"[^a-z0-9]+", " ", q).strip()
    filename_ids = []
    for doc in _known_documents():
        stem = re.sub(r"\.pdf$", "", doc["filename"], flags=re.I)
        aliases = {stem.lower(), re.sub(r"[^a-z0-9]+", " ", stem.lower()).strip()}
        if any(alias and alias in normalized for alias in aliases if len(alias) >= 4):
            filename_ids.append(doc["id"])
    plan.filename_doc_ids = filename_ids

    base = re.sub(r"\s+", " ", question).strip()
    expansions = [base]
    if plan.section_group:
        expansions.append(f"{base} {plan.section_group.replace('_', ' ')}")
    if plan.years:
        expansions.append(f"{base} fiscal year {' '.join(map(str, plan.years))}")
    if plan.numeric:
        expansions.append(f"{base} exact value amount percentage units table")
    plan.expanded_queries = list(dict.fromkeys(expansions))

    if settings.llm_query_rewrite:
        try:
            out = get_llm().complete_json(
                "Rewrite the finance question as a short, self-contained search query. "
                'Also identify whether it is fact_lookup, comparison, trend, or summary. Return JSON {"query":"...","intent":"..."}.',
                question)
            plan.search_text = out.get("query") or question
            plan.intent = out.get("intent") or plan.intent
            if plan.search_text not in plan.expanded_queries:
                plan.expanded_queries.insert(0, plan.search_text)
        except Exception as e:
            log.warning("query rewrite failed: %s", e)
    return plan


# ---- retrieval + rerank
def rerank(query: str, hits: list[dict], top_k: int) -> list[dict]:
    if not hits:
        return []

    stop = {"the", "and", "from", "what", "which", "year", "file", "about", "was", "were", "did"}
    terms = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 3 and t not in stop}
    numbers = set(re.findall(r"-?\d+(?:\.\d+)?", query))
    normalized_query = re.sub(r"[^a-z0-9]+", " ", query.lower()).strip()

    def score(hit: dict) -> float:
        text = f"{hit.get('filename', '')} {hit.get('section', '')} {hit.get('text', '')}".lower()
        normalized_text = re.sub(r"[^a-z0-9]+", " ", text).strip()
        lexical = sum(1.0 for term in terms if term in normalized_text)
        phrase = 0.25 if len(normalized_query) >= 12 and normalized_query in normalized_text else 0.0
        numeric = sum(0.12 for number in numbers if number in text)
        table_bonus = 0.20 if hit.get("type") == "table" and any(t in terms for t in (
            "table", "revenue", "margin", "total", "percentage", "amount", "change", "ratio", "expense")) else 0.0
        filename_bonus = 0.12 if hit.get("filename") and hit["filename"].lower() in normalized_query else 0.0
        return float(hit.get("score", 0.0)) + lexical * 0.06 + phrase + numeric + table_bonus + filename_bonus

    ranked = sorted(hits, key=score, reverse=True)
    unique, seen_chunks = [], set()
    for hit in ranked:
        chunk_key = (hit.get("id"), hit.get("page"), hit.get("text", "")[:120])
        if chunk_key in seen_chunks:
            continue
        seen_chunks.add(chunk_key)
        unique.append(hit)
        if len(unique) >= top_k:
            break
    return unique


def retrieve(plan: QueryPlan, doc_ids: Optional[list[str]], top_k: int) -> tuple[list[dict], dict]:
    selected_ids = plan.filename_doc_ids or doc_ids
    attempts = [plan.filters(selected_ids),
                {"doc_id": selected_ids, "company_norm": plan.companies},
                {"doc_id": selected_ids}]
    merged: dict[str, dict] = {}
    used: dict = {}
    for query_text in plan.expanded_queries[:4]:
        dense = embed_dense_query(query_text)
        sparse = embed_sparse_query(query_text)
        for f in attempts:
            hits = hybrid_search(dense, sparse, f, settings.retrieval_k)
            if hits:
                for hit in hits:
                    if hit["id"] not in merged or hit["score"] > merged[hit["id"]]["score"]:
                        merged[hit["id"]] = hit
                used = f
                break
    used = {k: v for k, v in used.items() if v not in (None, [], "")}
    if plan.filename_doc_ids:
        used["filename_routed_doc_ids"] = plan.filename_doc_ids
    hits = rerank(plan.search_text, list(merged.values()), top_k)
    return hits, used


# ---- generation
ANSWER_SYSTEM = """You are a precise financial analyst. Use ONLY the numbered evidence supplied below.
Rules:
1. Start with the exact answer in the first sentence: "X" or "The answer is X." Use no generic preamble.
2. Quote exact numbers, units, currencies, fiscal periods, and labels. Never estimate or infer a missing value.
3. Prefer retrieved table values over narrative prose when they conflict.
4. If verified calculations are supplied, use their result instead of doing arithmetic.
5. Explain multi-step arithmetic using cited evidence numbers in 1-2 short sentences.
6. If evidence is insufficient, say: "The supplied evidence does not contain enough information." Do not guess.
7. Return valid JSON with keys: answer, explanation, key_points, used.
8. Keep `answer` to one short value or phrase. Put supporting detail in `explanation` and 4-5 concise facts in `key_points`.
9. Cite evidence as [1], [2]. Name the filename and page for important conclusions.
"""


def generate(question: str, evidence: list[dict], calcs: list[dict]) -> dict:
    ctx = "\n\n".join(
        f"[{i}] {e['filename']} | page {e['page']} | {e.get('section') or 'n/a'} | {e['type']}\n{e['text']}"
        for i, e in enumerate(evidence, 1))
    calc_txt = "\n".join(
        f"- {c['name']} = {c['result']} {c['unit']}  (from {c['expression']}; inputs {c['inputs']}; "
        f"{'verified in evidence' if c['verified'] else 'UNVERIFIED'})" for c in calcs)
    user = f"Question: {question}\n\nEvidence:\n{ctx}\n\nVerified calculations:\n{calc_txt or 'none'}"
    return get_llm().complete_json(ANSWER_SYSTEM, user)


def run_query(question: str, doc_ids: Optional[list[str]] = None, top_k: Optional[int] = None) -> dict:
    top_k = top_k or settings.top_k
    plan = understand_query(question)
    evidence, used_filters = retrieve(plan, doc_ids, top_k)
    if not evidence:
        return {"answer": "I couldn't find anything relevant. Upload a filing first, or rephrase the question.",
                "explanation": "", "key_points": [], "pages": [], "evidence": [], "calculations": [],
                "filters": used_filters, "intent": plan.intent,
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

    llm = get_llm()
    calcs = run_numerical_reasoning(llm, question, evidence) if plan.numeric else []
    try:
        out = generate(question, evidence, calcs)
    except Exception as exc:
        log.warning("answer generation failed: %s", exc)
        cited = evidence[:3]
        snippets = " ".join(e["text"].strip().replace("\n", " ")[:900] for e in cited)
        verified_calcs = [c for c in calcs if c.get("verified") and c.get("result") is not None]
        if verified_calcs:
            calc_summary = "; ".join(
                f"{c['name']} is {c['result']} {c['unit']}" for c in verified_calcs[:3])
            fallback_answer = f"The verified result is {calc_summary}. The relevant evidence is: {snippets[:2200]}"
        else:
            fallback_answer = f"The relevant evidence indicates: {snippets[:2200]}"
        return {
            "answer": fallback_answer,
            "explanation": "Evidence-only fallback while the configured LLM provider is unavailable.",
            "key_points": [e["filename"] + " — page " + str(e["page"]) for e in cited[:4]],
            "pages": sorted({e["page"] for e in cited}),
            "evidence": evidence,
            "calculations": calcs,
            "filters": used_filters,
            "intent": plan.intent,
            "token_usage": llm.last_usage,
        }
    used = [i - 1 for i in out.get("used", []) if isinstance(i, int) and 0 < i <= len(evidence)]
    cited = [evidence[i] for i in used] or evidence[:3]
    key_points = [str(point).strip() for point in out.get("key_points", []) if str(point).strip()][:5]
    answer = str(out.get("answer", "")).strip()
    if not answer:
        snippets = " ".join(e["text"].strip().replace("\n", " ")[:600] for e in cited)
        answer = f"The supplied evidence indicates: {snippets[:1800]}"
    return {
        "answer": answer,
        "explanation": out.get("explanation", ""),
        "key_points": key_points,
        "pages": sorted({e["page"] for e in cited}),
        "evidence": evidence,
        "calculations": calcs,
        "filters": used_filters,
        "intent": plan.intent,
        "token_usage": llm.last_usage,
    }
