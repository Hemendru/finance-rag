"""
NUMERICAL REASONING  (Python + pandas + SymPy)
The LLM never does arithmetic. It only *picks* numbers from the evidence and
proposes formulas; SymPy computes them and pandas-parsed tables verify that every
input number really appears in the retrieved evidence.
"""
import re
from typing import Optional

import pandas as pd
from sympy import Abs, log, sqrt
from sympy.parsing.sympy_parser import parse_expr

from ..llm import LLM

_NUM_CELL = re.compile(r"^\(?[-−]?\$?\s*[\d,]+(\.\d+)?\)?\s*%?$")
_NUM_IN_TEXT = re.compile(r"\(?-?\$?\d[\d,]*\.?\d*\)?")
_SAFE_EXPR = re.compile(r"^[A-Za-z0-9_+\-*/().,\s^]+$")


def parse_number(s: str) -> Optional[float]:
    s = str(s).strip()
    if not _NUM_CELL.match(s):
        return None
    neg = s.startswith("(") or s.startswith("-") or s.startswith("−")
    cleaned = re.sub(r"[^\d.]", "", s)
    try:
        v = float(cleaned)
    except ValueError:
        return None
    return -v if neg else v


def markdown_to_frame(md: str) -> pd.DataFrame:
    rows = [[c.strip() for c in l.strip().strip("|").split("|")]
            for l in md.splitlines() if l.strip().startswith("|")]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) or c == "" for c in r)]
    if len(rows) < 2:
        return pd.DataFrame()
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    seen, header = {}, []
    for i, h in enumerate(rows[0]):
        h = h or f"col{i}"
        seen[h] = seen.get(h, 0) + 1
        header.append(h if seen[h] == 1 else f"{h}_{seen[h]}")
    return pd.DataFrame(rows[1:], columns=header)


def evidence_numbers(ev: dict) -> set[float]:
    """Every number found in one evidence chunk (table cells parsed via pandas)."""
    nums: set[float] = set()
    if ev["type"] == "table":
        df = markdown_to_frame(ev["text"])
        for v in df.to_numpy().ravel():
            n = parse_number(v)
            if n is not None:
                nums.add(abs(n))
    for m in _NUM_IN_TEXT.findall(ev["text"]):
        n = parse_number(m.strip())
        if n is not None:
            nums.add(abs(n))
    return nums


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def _safe_eval(expr: str, values: dict[str, float]) -> Optional[float]:
    expr = expr.replace("^", "**")
    # whitelist characters; block dunder names and attribute access (e.g. "x.real")
    if not _SAFE_EXPR.match(expr) or "__" in expr or re.search(r"[A-Za-z_]\s*\.", expr):
        return None
    try:
        out = parse_expr(expr, local_dict={**values, "sqrt": sqrt, "log": log, "Abs": Abs})
        return float(out)
    except Exception:
        return None


SYSTEM = """You prepare calculations for a financial question using ONLY the numbered evidence.
Return JSON: {"variables": {"<snake_case_name>": {"value": <number>, "evidence": <n>}},
"calculations": [{"name": "...", "expression": "<formula using variable names>", "unit": "%|USD|x|..."}]}
Rules: copy numbers exactly as shown (convert "(1,234)" to -1234; do not rescale units);
percentages are expressed with *100 inside the expression; no calculation if nothing is needed
-> {"variables": {}, "calculations": []}."""


def run_numerical_reasoning(llm: LLM, question: str, evidence: list[dict]) -> list[dict]:
    ctx = "\n\n".join(f"[{i}] (page {e['page']}, {e['type']})\n{e['text']}"
                      for i, e in enumerate(evidence, 1))
    try:
        plan = llm.complete_json(SYSTEM, f"Question: {question}\n\nEvidence:\n{ctx}")
    except Exception:
        return []
    variables = plan.get("variables") or {}
    values: dict[str, float] = {}
    verified: dict[str, bool] = {}
    for name, spec in variables.items():
        try:
            v = float(spec["value"])
            ev_idx = int(spec.get("evidence", 0)) - 1
        except (KeyError, TypeError, ValueError):
            continue
        values[name] = v
        pool = evidence_numbers(evidence[ev_idx]) if 0 <= ev_idx < len(evidence) else set()
        verified[name] = any(_close(abs(v), n) for n in pool)

    results = []
    for calc in plan.get("calculations") or []:
        expr = str(calc.get("expression", ""))
        used = {k: values[k] for k in values if re.search(rf"\b{re.escape(k)}\b", expr)}
        results.append({
            "name": str(calc.get("name", "result")), "expression": expr,
            "result": _safe_eval(expr, values), "unit": str(calc.get("unit", "")),
            "inputs": used, "verified": bool(used) and all(verified.get(k) for k in used),
        })
    return results
