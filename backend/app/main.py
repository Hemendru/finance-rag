import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import router
from .config import settings
from .db import init_db

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    # Collection and embedding setup are intentionally lazy; model downloads must
    # not prevent the API health endpoint from becoming available at startup.
    yield


app = FastAPI(title="Financial Document RAG", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(router)
app.include_router(router, prefix="/api")


@app.get("/health")
def health():
    configured = {
        "openai": bool(settings.openai_api_key),
        "huggingface": bool(settings.huggingface_api_key),
        "gemini": bool(settings.google_api_key),
        "anthropic": bool(settings.anthropic_api_key),
        "local": True,
    }
    return {
        "status": "ok",
        "llm": f"{settings.llm_provider}:{settings.model_name}",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.model_name,
        "llm_fallbacks": [p.strip() for p in settings.llm_fallback_providers.split(",") if p.strip()],
        "llm_configured": configured,
        "frontend": {"api_base": "/api", "llm_config_source": "backend"},
    }


FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend-dist"
if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        requested = FRONTEND_DIST / full_path
        if full_path and requested.is_file():
            return FileResponse(requested)
        return FileResponse(FRONTEND_DIST / "index.html")
