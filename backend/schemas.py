"""Hợp đồng JSON và dữ liệu SSE công khai của MediRAG."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

import config

RecordId = Annotated[int, Field(gt=0, le=2**63 - 1)]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    conversation_id: RecordId | None = None
    stream: bool = False


class Source(BaseModel):
    citation_id: int | None = Field(default=None, gt=0)
    id: int
    document_id: int
    filename: str
    page: int | None
    text: str


class ChatResponse(BaseModel):
    conversation_id: int
    answer: str
    sources: list[Source]
    truncated: bool
    saved: bool


class StreamEvent(BaseModel):
    type: Literal["metadata", "sources", "token", "done", "error"]
    conversation_id: int | None = None
    sources: list[Source] | None = None
    delta: str | None = None
    result: ChatResponse | None = None
    detail: str | None = None


class DocumentResponse(BaseModel):
    id: int
    filename: str
    added_at: str
    chunk_count: int


class UploadResponse(BaseModel):
    document: DocumentResponse
    duplicate: bool
    notices: list[str]


class ConversationSummary(BaseModel):
    id: int
    title: str
    created_at: str
    message_count: int


class MessageResponse(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: str
    sources: list[Source]


class ConversationResponse(BaseModel):
    id: int
    title: str
    created_at: str
    messages: list[MessageResponse]


class HealthResponse(BaseModel):
    llm_model: str
    status: Literal["ok", "degraded"]
    backend: Literal["ok"] = "ok"
    embedding_ready: bool
    index_ready: bool
    ollama_ready: bool
    model_available: bool
