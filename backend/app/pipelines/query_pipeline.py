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
    terms = {t for t in re.findall(r"[a-z0-9]{3,}", query.lower()) if t not in {"the", "and", "from", "what", "year", "file"}}

    def score(hit: dict) -> float:
        text = f"{hit.get('filename', '')} {hit.get('section', '')} {hit.get('text', '')}".lower()
        lexical = sum(1 for term in terms if term in text)
        type_bonus = 0.15 if hit.get("type") == "table" and any(t in terms for t in ("table", "revenue", "margin", "total", "percentage")) else 0.0
        return float(hit.get("score", 0.0)) + lexical * 0.035 + type_bonus

    ranked = sorted(hits, key=score, reverse=True)
    unique, seen = [], set()
    for hit in ranked:
        key = (hit.get("id"), hit.get("page"))
        if key not in seen:
            seen.add(key)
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
            if len(hits) >= 3:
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
ANSWER_SYSTEM = """You are a careful financial analyst. Answer ONLY from the numbered evidence.
If the evidence does not contain the answer, say so plainly. Quote figures exactly, with units
and fiscal period. If 'Verified calculations' are given, use those results instead of computing.
For the main answer, provide 4-5 complete sentences. Add 4-5 short key_points. Do not invent facts.
For comparisons or multi-file questions, state which filename and page each conclusion comes from.
Return JSON: {"answer":"<4-5 sentence final answer>","explanation":"<short reasoning, cite like [1], [2]>",
"key_points":["<point 1>",...],"used":[<evidence numbers relied on>]}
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
        snippets = " ".join(e["text"].strip().replace("\n", " ")[:500] for e in cited)
        return {
            "answer": "No configured LLM provider is currently available. " + snippets,
            "explanation": "Evidence-only fallback; configure an OpenAI, Hugging Face, Gemini, Anthropic, or local provider key.",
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
    return {
        "answer": out.get("answer", ""),
        "explanation": out.get("explanation", ""),
        "key_points": key_points,
        "pages": sorted({e["page"] for e in cited}),
        "evidence": evidence,
        "calculations": calcs,
        "filters": used_filters,
        "intent": plan.intent,
        "token_usage": llm.last_usage,
    }
