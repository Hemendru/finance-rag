from typing import Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=2)
    doc_ids: Optional[list[str]] = None
    top_k: Optional[int] = None


class Evidence(BaseModel):
    id: str
    doc_id: str
    filename: str
    page: int
    section: str = ""
    type: str = "text"          # text | table | chart
    text: str
    score: float = 0.0


class Calculation(BaseModel):
    name: str
    expression: str
    result: Optional[float] = None
    unit: str = ""
    inputs: dict[str, float] = {}
    verified: bool = False


class ChatResponse(BaseModel):
    answer: str
    explanation: str = ""
    key_points: list[str] = []
    intent: str = "fact_lookup"
    token_usage: dict = {}
    pages: list[int] = []
    evidence: list[Evidence] = []
    calculations: list[Calculation] = []
    filters: dict = {}
