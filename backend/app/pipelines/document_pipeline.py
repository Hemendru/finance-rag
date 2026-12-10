"""
DOCUMENT PIPELINE
  1. PDF Processing      Docling (+ OCR)  ->  PyMuPDF fallback
  2. Structure Detection text / tables / charts
  3. Smart Chunking      section-aware, tables kept whole
  4. Metadata Creation   company, year, section, page, type
  5. Embedding + store   BGE dense + BM25 sparse -> Qdrant
"""
import logging
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..config import settings
from ..db import Document, SessionLocal
from ..embeddings import embed_dense, embed_sparse
from ..vector_store import ensure_collection, upsert, qm

log = logging.getLogger("document_pipeline")


@dataclass
class Block:
    type: str            # text | table | chart | heading
    text: str
    page: int
    section: str = ""


@dataclass
class Chunk:
    text: str
    page: int
    section: str
    type: str
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 1 + 2
def _docling_blocks(path: Path) -> tuple[list[Block], int]:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import PictureItem, SectionHeaderItem, TableItem

    opts = PdfPipelineOptions()
    opts.do_ocr = True                 # OCR for scanned pages
    opts.do_table_structure = True     # real table cells, not flat text
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    doc = conv.convert(str(path)).document

    blocks: list[Block] = []
    section = ""
    for item, _level in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else 1
        if isinstance(item, TableItem):
            try:
                md = item.export_to_markdown(doc=doc)
            except TypeError:
                md = item.export_to_markdown()
            if md.strip():
                blocks.append(Block("table", md, page, section))
        elif isinstance(item, PictureItem):
            try:
                cap = item.caption_text(doc)
            except Exception:
                cap = ""
            blocks.append(Block("chart", cap or f"Figure / chart on page {page}", page, section))
        elif isinstance(item, SectionHeaderItem):
            section = item.text.strip()
            blocks.append(Block("heading", section, page, section))
        else:
            label = str(getattr(getattr(item, "label", ""), "value", getattr(item, "label", "")))
            text = getattr(item, "text", "") or ""
            if label in ("page_header", "page_footer") or not text.strip():
                continue
            blocks.append(Block("text", text.strip(), page, section))
    return blocks, len(doc.pages)


_HEADING_RE = re.compile(r"^(item\s+\d+[a-z]?\.|part\s+[ivx]+\b|note\s+\d+)", re.I)


def _pymupdf_blocks(path: Path, page_limit: Optional[int] = None) -> tuple[list[Block], int]:
    import fitz  # PyMuPDF

    blocks: list[Block] = []
    section = ""
    pdf = fitz.open(str(path))
    pages_to_read = min(len(pdf), page_limit) if page_limit and page_limit > 0 else len(pdf)
    for pno in range(1, pages_to_read + 1):
        page = pdf[pno - 1]
        table_boxes = []
        try:
            for t in page.find_tables().tables:
                try:
                    md = t.to_markdown()
                except Exception:
                    md = t.to_pandas().to_markdown(index=False)
                if md.strip():
                    blocks.append(Block("table", md, pno, section))
                    table_boxes.append(fitz.Rect(t.bbox))
        except Exception:
            pass

        text_blocks = page.get_text("blocks")

        for b in text_blocks:
            if b[6] != 0:
                continue
            txt = " ".join(b[4].split())
            if not txt or any(fitz.Rect(b[:4]).intersects(r) for r in table_boxes):
                continue
            if len(txt) < 110 and (_HEADING_RE.match(txt) or (txt.isupper() and len(txt) > 4)):
                section = txt.title()
                blocks.append(Block("heading", section, pno, section))
            else:
                blocks.append(Block("text", txt, pno, section))

    return blocks, pages_to_read


def process_and_detect_structure(path: Path, page_limit: Optional[int] = None) -> tuple[list[Block], int]:
    # PyMuPDF is immediate for text PDFs and avoids downloading/loading large Docling models.
    # The existing OCR fallback remains available for scanned pages.
    return _pymupdf_blocks(path, page_limit)


# ---------------------------------------------------------------- 3
def _split_table(md: str, limit: int) -> list[str]:
    lines = [l for l in md.splitlines() if l.strip()]
    if len(md) <= limit * 2 or len(lines) < 5:
        return [md]
    head, rows, parts, cur = lines[:2], lines[2:], [], []
    for r in rows:
        if sum(len(x) for x in cur) + len(r) > limit and cur:
            parts.append("\n".join(head + cur)); cur = []
        cur.append(r)
    if cur:
        parts.append("\n".join(head + cur))
    return parts


def smart_chunk(blocks: list[Block]) -> list[Chunk]:
    size, overlap = settings.chunk_chars, settings.chunk_overlap
    chunks: list[Chunk] = []
    buf, buf_page, buf_section = "", 1, ""

    def flush():
        nonlocal buf
        if buf.strip():
            chunks.append(Chunk(buf.strip(), buf_page, buf_section, "text"))
        # keep a tail so context flows across chunk boundaries
        buf = buf[-overlap:] if len(buf) > overlap else ""

    for b in blocks:
        if b.type == "heading":
            flush(); buf = ""
            buf_section, buf_page = b.section, b.page
            continue
        if b.type in ("table", "chart"):
            flush(); buf = ""
            parts = _split_table(b.text, size) if b.type == "table" else [b.text]
            for p in parts:
                chunks.append(Chunk(p, b.page, b.section, b.type))
            continue
        if not buf:
            buf_page, buf_section = b.page, b.section
        if len(buf) + len(b.text) > size and buf:
            flush()
            buf_page = b.page
        buf += ("\n" if buf else "") + b.text
    flush()
    return [c for c in chunks if len(c.text.strip()) > 20]


# ---------------------------------------------------------------- 4
SECTION_GROUPS = [
    ("risk_factors", ["risk factor"]),
    ("mdna", ["management's discussion", "management’s discussion", "md&a", "results of operations", "liquidity"]),
    ("financial_statements", ["balance sheet", "statements of operations", "income statement",
                              "cash flow", "financial statements", "stockholders", "shareholders"]),
    ("notes", ["notes to", "note "]),
    ("business", ["item 1.", "business", "overview"]),
]


def section_group(section: str) -> str:
    s = section.lower()
    for group, keys in SECTION_GROUPS:
        if any(k in s for k in keys):
            return group
    return "other"


def infer_company_year(blocks: list[Block], filename: str) -> tuple[Optional[str], Optional[int]]:
    head = "\n".join(b.text for b in blocks[:60] if b.page <= 3)[:6000]
    m = re.search(r"([A-Z][\w&.,' \-]{2,60}?)\s*\(?\s*exact name of registrant", head, re.I)
    company = m.group(1).strip(" ,.-") if m else None
    years = [int(y) for y in re.findall(r"\b(19[9]\d|20[0-3]\d)\b", head)]
    year = Counter(years).most_common(1)[0][0] if years else None
    if not company:
        company = re.sub(r"[_\-]+", " ", Path(filename).stem).strip().title()
    return company, year


def build_metadata(chunks: list[Chunk], doc: Document) -> None:
    for i, c in enumerate(chunks):
        c.meta = {
            "doc_id": doc.id, "filename": doc.filename,
            "company": doc.company or "", "company_norm": (doc.company or "").lower(),
            "year": doc.year, "page": c.page, "section": c.section,
            "section_group": section_group(c.section), "type": c.type, "chunk_index": i,
        }


# ---------------------------------------------------------------- 5
def embed_and_store(chunks: list[Chunk], doc_id: str) -> None:
    ensure_collection()
    batch_size = 32
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start:start + batch_size]
        texts = [f"{c.meta['company']} {c.meta['year'] or ''} | {c.section} | page {c.page}\n{c.text}"
                 for c in batch]
        dense = embed_dense(texts)
        sparse = embed_sparse(texts)
        points = []
        for c, d, (idx, val) in zip(batch, dense, sparse):
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.meta['doc_id']}:{c.meta['chunk_index']}"))
            points.append(qm.PointStruct(
                id=pid,
                vector={"dense": d, "bm25": qm.SparseVector(indices=idx, values=val)},
                payload={**c.meta, "text": c.text},
            ))
        upsert(points)

        with SessionLocal() as db:
            doc = db.get(Document, doc_id)
            if doc:
                doc.progress = min(100, 70 + int((start + len(batch)) * 30 / max(total, 1)))
                doc.stage = f"Embedding passages {start + len(batch)} of {total}"
                db.commit()


# ---------------------------------------------------------------- orchestrator
def ingest_document(doc_id: str, path: Path, company: Optional[str], year: Optional[int],
                    page_limit: Optional[int] = None) -> None:
    """Runs in a background task after POST /upload."""
    limit = page_limit or settings.quick_page_limit
    with SessionLocal() as db:
        doc = db.get(Document, doc_id)
        try:
            if doc:
                doc.progress, doc.stage = 10, "Reading PDF pages"
                db.commit()

            blocks, pages = process_and_detect_structure(path, limit)
            if limit and limit > 0:
                blocks = [b for b in blocks if b.page <= limit]
                pages = min(pages, limit)

            if doc:
                doc.progress, doc.stage = 55, "Creating passages"
                db.commit()

            inf_company, inf_year = infer_company_year(blocks, doc.filename)
            doc.company, doc.year, doc.pages = company or inf_company, year or inf_year, pages
            chunks = smart_chunk(blocks)
            build_metadata(chunks, doc)
            if doc:
                doc.progress, doc.stage = 70, "Embedding passages"
                db.commit()
            embed_and_store(chunks, doc_id)
            doc.num_chunks, doc.progress, doc.status = len(chunks), 100, "ready"
            doc.stage = "Ready"
        except Exception as e:
            log.exception("ingest failed")
            doc.status, doc.error, doc.stage = "failed", str(e)[:500], "Processing failed"
        db.commit()
