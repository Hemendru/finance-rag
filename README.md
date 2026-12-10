# FinSearchAI — Financial Document RAG

FinSearchAI searches selected PDF filings, understands comparison/trend/summary questions, routes filename mentions to the correct document, retrieves evidence across text/tables/charts, and generates grounded 4-5 sentence answers with 4-5 key takeaways.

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
| `backend/app/evaluation/run_eval.py` | Context Recall/Precision/Relevance, Hit Rate, MRR, NDCG, answer quality, RAGAS, and token usage |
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

## Quality metrics

- **Context Recall**: whether the retrieved passages include the gold evidence needed to answer.
- **Context Precision**: the fraction of retrieved passages that are actually relevant.
- **Context Relevance**: how much retrieved context is useful for the question.
- **Hit Rate**: the percentage of questions where at least one relevant passage appears in the top K.
- **MRR**: rewards relevant passages that appear earlier in the ranking.
- **NDCG**: evaluates the full ranked result list, with stronger credit for higher positions.
- **Token Usage**: prompt and response tokens consumed for cost and efficiency tracking.

FinSearchAI differs from general ChatGPT: it searches only the uploaded documents, identifies the exact source file/page, verifies calculations from evidence, and can limit a question to selected PDFs. ChatGPT answers from model knowledge and generally may not have private uploaded-file grounding unless a document tool is active.
