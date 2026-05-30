from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PipelineStep(str, Enum):
    QUERY_RECEIVED = "query_received"
    QUERY_REWRITTEN = "query_rewritten"
    RETRIEVING = "retrieving"
    CONTEXT_RETRIEVED = "context_retrieved"
    GENERATING = "generating"
    DRAFT_READY = "draft_ready"
    VERIFYING = "verifying"
    CORRECTION = "correction"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"


class CheckResult(BaseModel):
    name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class VerificationResult(BaseModel):
    passed: bool
    checks: list[CheckResult]
    overall_score: float
    action: str  # "pass" | "re_retrieve" | "revise_answer"


class RetrievedChunk(BaseModel):
    content: str
    source: str
    score: float


class PipelineEvent(BaseModel):
    step: PipelineStep
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str
    max_iterations: int | None = None


class QueryResponse(BaseModel):
    query: str
    rewritten_query: str
    answer: str
    passed_verification: bool
    iterations: int
    events: list[PipelineEvent]
    retrieved_chunks: list[RetrievedChunk]
    verification: VerificationResult | None = None


class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    message: str


class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    llm_configured: bool
