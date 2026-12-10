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

    def filters(self, doc_ids: Optional[list[str]] = None) -> dict:
        return {"doc_id": doc_ids, "company_norm": self.companies, "year": self.years,
                "section_group": self.section_group, "type": self.type}


def _known_companies() -> list[str]:
    with SessionLocal() as db:
        rows = db.execute(select(Document.company).where(Document.status == "ready")).scalars()
        return sorted({(c or "").lower() for c in rows if c})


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

    if settings.llm_query_rewrite:  # optional LLM step
        try:
            out = get_llm().complete_json(
                "Rewrite the finance question as a short, self-contained search query. "
                'Return JSON {"query": "..."}.', question)
            plan.search_text = out.get("query") or question
        except Exception as e:
            log.warning("query rewrite failed: %s", e)
    return plan


# ---- retrieval + rerank
def rerank(query: str, hits: list[dict], top_k: int) -> list[dict]:
    if not hits:
        return []
    return sorted(hits, key=lambda h: h.get("score", 0.0), reverse=True)[:top_k]


def retrieve(plan: QueryPlan, doc_ids: Optional[list[str]], top_k: int) -> tuple[list[dict], dict]:
    dense = embed_dense_query(plan.search_text)          # 2. query embedding
    sparse = embed_sparse_query(plan.search_text)
    attempts = [plan.filters(doc_ids),                   # 3. metadata filter (strict -> relaxed)
                {"doc_id": doc_ids, "company_norm": plan.companies},
                {"doc_id": doc_ids}]
    for f in attempts:
        hits = hybrid_search(dense, sparse, f, settings.retrieval_k)
        if len(hits) >= 3:
            break
    used = {k: v for k, v in f.items() if v not in (None, [], "")}
    return rerank(plan.search_text, hits, top_k), used


# ---- generation
ANSWER_SYSTEM = """You are a careful financial analyst. Answer ONLY from the numbered evidence.
If the evidence does not contain the answer, say so plainly. Quote figures exactly, with units
and fiscal period. If 'Verified calculations' are given, use those results instead of computing.
Return JSON: {"answer": "<1-3 sentence final answer>", "explanation": "<short reasoning, cite like [1], [2]>",
"used": [<evidence numbers you relied on>]}"""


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
                "explanation": "", "pages": [], "evidence": [], "calculations": [], "filters": used_filters}

    # text / table / chart evidence stay in one ranked list; their `type` drives the UI
    calcs = run_numerical_reasoning(get_llm(), question, evidence) if plan.numeric else []
    try:
        out = generate(question, evidence, calcs)
    except Exception as exc:
        log.warning("answer generation failed: %s", exc)
        cited = evidence[:3]
        snippets = " ".join(e["text"].strip().replace("\n", " ")[:500] for e in cited)
        return {
            "answer": "No configured LLM provider is currently available. " + snippets,
            "explanation": "Evidence-only fallback; configure an OpenAI, Hugging Face, Gemini, Anthropic, or local provider key.",
            "pages": sorted({e["page"] for e in cited}),
            "evidence": evidence,
            "calculations": calcs,
            "filters": used_filters,
        }
    used = [i - 1 for i in out.get("used", []) if isinstance(i, int) and 0 < i <= len(evidence)]
    cited = [evidence[i] for i in used] or evidence[:3]
    return {
        "answer": out.get("answer", ""), "explanation": out.get("explanation", ""),
        "pages": sorted({e["page"] for e in cited}),
        "evidence": evidence, "calculations": calcs, "filters": used_filters,
    }
