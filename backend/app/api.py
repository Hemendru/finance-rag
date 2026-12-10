import uuid
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import settings
from .db import Document, SessionLocal
from .pipelines.document_pipeline import ingest_document
from .pipelines.query_pipeline import run_query
from .schemas import ChatRequest, ChatResponse, Evidence
from .vector_store import delete_document, get_point

router = APIRouter()


@router.post("/upload")
async def upload(background: BackgroundTasks, file: UploadFile = File(...),
                 company: Optional[str] = Form(None), year: Optional[int] = Form(None),
                 page_limit: Optional[int] = Form(None)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    doc_id = str(uuid.uuid4())
    path = settings.upload_dir / f"{doc_id}.pdf"
    path.write_bytes(await file.read())
    with SessionLocal() as db:
        doc = Document(id=doc_id, filename=file.filename, company=company, year=year)
        db.add(doc); db.commit()
        out = doc.to_dict()
    background.add_task(ingest_document, doc_id, path, company, year, page_limit)
    return out


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        return run_query(req.question, req.doc_ids, req.top_k)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@router.get("/documents")
def documents():
    with SessionLocal() as db:
        rows = db.query(Document).order_by(Document.created_at.desc()).all()
        return [d.to_dict() for d in rows]


@router.get("/documents/{doc_id}/file")
def document_file(doc_id: str):
    path = settings.upload_dir / f"{doc_id}.pdf"
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": "inline"})


@router.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    with SessionLocal() as db:
        doc = db.get(Document, doc_id)
        if not doc:
            raise HTTPException(404, "Document not found")
        db.delete(doc); db.commit()
    delete_document(doc_id)
    (settings.upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
    return {"deleted": doc_id}


@router.get("/sources/{source_id}", response_model=Evidence)
def source(source_id: str):
    p = get_point(source_id)
    if not p:
        raise HTTPException(404, "Source not found")
    return Evidence(id=p["id"], doc_id=p["doc_id"], filename=p["filename"], page=p["page"],
                    section=p.get("section", ""), type=p["type"], text=p["text"])
