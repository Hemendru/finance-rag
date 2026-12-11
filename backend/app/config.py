from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg2://rag:rag@localhost:5432/financerag"
    qdrant_url: str = "http://localhost:6333"
    qdrant_path: str = "./data/qdrant"
    qdrant_collection: str = "financial_chunks"
    data_dir: Path = Path("./data")

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    sparse_model: str = "Qdrant/bm25"

    llm_provider: str = "openai"  # openai | huggingface | gemini | anthropic | local
    llm_fallback_providers: str = ""
    llm_model: str = ""
    openai_api_key: str = ""
    huggingface_api_key: str = ""
    huggingface_base_url: str = "https://router.huggingface.co/v1"
    huggingface_model: str = "HuggingFaceH4/zephyr-7b-beta"
    google_api_key: str = ""
    anthropic_api_key: str = ""
    local_llm_base_url: str = "http://localhost:11434/v1"
    llm_query_rewrite: bool = False

    retrieval_k: int = 50   # candidates pulled from dense + BM25 hybrid search
    top_k: int = 10         # evidence kept after reranking
    chunk_chars: int = 1800
    chunk_overlap: int = 300
    quick_page_limit: int = 0
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def model_name(self) -> str:
        defaults = {
            "openai": "gpt-4o-mini",
            "huggingface": settings.huggingface_model,
            "gemini": "gemini-3.5-flash-lite",
            "anthropic": "claude-sonnet-5-5",
            "local": "llama3.1",
        }
        return self.llm_model or defaults.get(self.llm_provider, "gpt-4o-mini")

    @property
    def upload_dir(self) -> Path:
        p = self.data_dir / "uploads"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
