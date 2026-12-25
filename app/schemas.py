from typing import Literal
from pydantic import BaseModel, Field

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    filename: str
    pages_parsed: int
    chunks_indexed: int


class Citation(BaseModel):
    source: str
    page: int
    quote: str = Field(..., max_length=240)


class AskPdfRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2_000)
    top_k: int = Field(default=4, ge=1, le=10)


class RagAnswer(BaseModel):
    answer: str
    grounded: bool
    citations: list[Citation]

class ClassifyRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10_000)


class ClassificationResult(BaseModel):
    category: Literal["billing", "bug", "feature_request", "account", "other"]
    urgency: int = Field(..., ge=1, le=5, description="1 = low, 5 = critical")
    needs_escalation: bool
    summary: str = Field(..., max_length=300)


class SummarizeRequest(BaseModel):
    notes: str = Field(..., min_length=1, max_length=50_000)
    max_bullets: int = Field(default=5, ge=1, le=12)


class SummaryResult(BaseModel):
    key_takeaways: list[str]
    action_items: list[str]
    open_questions: list[str]
