from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: Optional[int] = Field(None, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("question must contain at least 3 non-space characters")
        return v


class Source(BaseModel):
    file: str
    section: str
    passage: str
    score: float


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    sources: List[Source]
    latency_ms: float


class IngestResponse(BaseModel):
    documents: int
    chunks: int
