# Filing Desk — Financial Document RAG

Upload annual reports / 10-Ks, ask questions, get a **grounded answer + page number + the exact evidence**.
Built from the architecture diagram, using the same tool stack.

```
React (Vite + Tailwind) ──► FastAPI (Pydantic + Uvicorn)
                              ├─ Document pipeline: Docling + OCR + PyMuPDF → structure → smart chunks → metadata → BGE
                              └─ Query pipeline:    understanding → BGE query embedding → metadata filter
                                   ↓
                         Qdrant (dense + BM25 sparse + payload) → RRF hybrid retrieval → BGE reranker
                                   ↓
                         text / table / chart evidence → Python + pandas + SymPy → LLM (GPT / Gemini / Claude / local)
                                   ↓
                         Answer + page number + evidence chunks → React page viewer
Offline: FinanceBench / custom JSONL → RAGAS + metrics (Recall@K, MRR, EM, F1, BLEU, numeric accuracy, faithfulness)
```

## Run it
Prerequisites: **Python 3.10+, Node 18+, Docker**.

```bash
# macOS / Linux / WSL
scripts/setup.sh          # starts Qdrant + PostgreSQL, installs Python + npm packages
nano backend/.env         # set LLM_PROVIDER and the matching API key
scripts/dev.sh            # backend :8000, frontend :5173
```
Windows: run `scripts\setup.bat`, edit `backend\.env`, then `scripts\dev.bat`.
Open **http://localhost:5173**. API docs: http://localhost:8000/docs.

The first upload/question downloads the BGE models (a few hundred MB) and Docling's layout/OCR models. Be patient once.

## Folder map
| Path | What it does |
|---|---|
| `backend/app/pipelines/document_pipeline.py` | Steps 1–5 of the document pipeline |
| `backend/app/pipelines/query_pipeline.py` | Query understanding, filtering, retrieval, rerank, generation |
| `backend/app/vector_store.py` | Qdrant collection, hybrid (dense + BM25) search with RRF |
| `backend/app/reasoning/numerical.py` | pandas table parsing + SymPy calculations + input verification |
| `backend/app/llm.py` | OpenAI / Gemini / Anthropic / local through one interface |
| `backend/app/evaluation/run_eval.py` | Offline evaluation (RAGAS + retrieval/answer metrics) |
| `frontend/src` | Sidebar (upload), Chat, Evidence (PDF page + passage) |

## API
`POST /upload` · `POST /chat` · `GET /documents` · `GET /sources/{id}` · plus `GET /documents/{id}/file`, `DELETE /documents/{id}`, `GET /health`.

## Evaluate
```bash
cd backend && source .venv/bin/activate
python -m app.evaluation.run_eval --dataset custom --path datasets/sample.jsonl --skip-ragas
python -m app.evaluation.run_eval --dataset financebench --limit 20   # upload the matching filings first
```
`datasets/sample.jsonl` holds placeholder answers: replace them with real questions for your own filings.
FinQA / TAT-QA: convert rows to `{"question","ground_truth","gold_evidence"}` JSONL. RAGAS needs an LLM key (it defaults to OpenAI).

## Notes
- **LLM choice**: `LLM_PROVIDER=openai|gemini|anthropic|local`. `local` works with any OpenAI-compatible server (Ollama, LM Studio).
- **Better quality**: set `EMBED_MODEL=BAAI/bge-large-en-v1.5` (re-upload documents after changing it).
- **Scanned PDFs**: Docling OCR runs automatically; the PyMuPDF fallback OCR needs Tesseract installed.
- **Charts** are indexed by their caption and page. Reading values off a chart image would need a vision model (not included).
- Numbers are computed by SymPy; the UI flags any input it could not find in the retrieved evidence.
