"""FastAPI local, một worker; chạy bằng python backend/main.py."""

import asyncio
from contextlib import asynccontextmanager, closing
import logging
from pathlib import Path
import sqlite3
from time import perf_counter
from uuid import uuid4

from anyio import CancelScope
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

import config
import database
import pipeline
from schemas import (
    ChatRequest, ChatResponse, ConversationResponse, ConversationSummary,
    DocumentResponse, HealthResponse, RecordId, StreamEvent, UploadResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("medirag")


def initialize_resources():
    model = pipeline.initialize()
    with closing(database.open_database()) as connection:
        try:
            index, passages, signature = pipeline.sync_index(connection, model)
        except (OSError, ValueError, RuntimeError):
            # Không khóa người dùng khỏi /documents khi cache lỗi hoặc chunk cũ không encode được.
            logger.exception("Index recovery failed; SQLite is retained")
            index, passages, signature = None, [], None
    return model, index, passages, signature


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_lock = asyncio.Lock()
    app.state.model, app.state.index, app.state.passages, app.state.signature = (
        await run_in_threadpool(initialize_resources)
    )
    logger.info("Backend ready; one worker, %s chunks", len(app.state.passages))
    try:
        yield
    finally:
        app.state.index = app.state.model = None
        app.state.passages = []
        logger.info("Backend stopped")


app = FastAPI(title="Medly", version="0.2.0", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])
app.add_middleware(
    CORSMiddleware, allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"],
    allow_credentials=False,
)


@app.middleware("http")
async def local_request_limits(request: Request, call_next):
    origin = request.headers.get("origin")
    own_origins = {f"http://127.0.0.1:{config.API_PORT}", f"http://localhost:{config.API_PORT}"}
    if origin and origin not in {*config.CORS_ORIGINS, *own_origins}:
        return JSONResponse({"detail": "Origin không được phép."}, status_code=403)
    if request.method == "POST":
        # Yêu cầu độ dài đã biết để chặn upload trước khi multipart parser spools file.
        length = request.headers.get("content-length")
        if length is None:
            return JSONResponse({"detail": "Cần Content-Length; không nhận chunked request body."}, status_code=411)
        try:
            length = int(length)
        except ValueError:
            return JSONResponse({"detail": "Content-Length không hợp lệ."}, status_code=400)
        limit = config.MAX_REQUEST_BYTES if request.url.path.rstrip("/") == "/api/documents" else config.MAX_CHAT_BODY_BYTES
        if length < 0 or length > limit:
            return JSONResponse({"detail": "Request body vượt giới hạn."}, status_code=413)
    return await call_next(request)


@app.exception_handler(ValueError)
async def invalid_input(_request: Request, exc: ValueError):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(RuntimeError)
@app.exception_handler(OSError)
@app.exception_handler(sqlite3.Error)
async def resource_failure(_request: Request, exc: Exception):
    logger.error("Resource operation failed", exc_info=exc)
    return JSONResponse({"detail": "Thao tác thất bại; dữ liệu đã commit được giữ. Kiểm tra log backend."},
                        status_code=503)


@app.exception_handler(Exception)
async def unexpected_failure(_request: Request, exc: Exception):
    logger.error("Unexpected backend error", exc_info=exc)
    return JSONResponse({"detail": "Lỗi backend."}, status_code=500)


@app.get("/api/health", response_model=HealthResponse)
def health(request: Request):
    ollama_ready = model_available = False
    try:
        result = pipeline.ollama_json("/api/tags")
        models = result.get("models")
        ollama_ready = isinstance(models, list)
        model_available = ollama_ready and any(
            isinstance(item, dict) and item.get("name") == config.LLM_MODEL for item in models
        )
    except (OSError, RuntimeError, ValueError):
        logger.warning("Ollama health check unavailable")
    index_ready = request.app.state.index is not None
    return {"status": "ok" if index_ready and ollama_ready and model_available else "degraded",
            "llm_model": config.LLM_MODEL,
            "embedding_ready": request.app.state.model is not None, "index_ready": index_ready,
            "ollama_ready": ollama_ready, "model_available": model_available}


def document_operation(state, operation: str, filename=None, data=None, document_id=None):
    """Worker thread: connection riêng, khóa RAG được endpoint giữ bên ngoài."""
    with closing(database.open_database(initialize=False)) as connection:
        if operation == "add":
            doc_id, added, notices = pipeline.ingest_document(connection, state.model, filename, data)
            changed = added
        else:
            if not database.delete_document(connection, document_id):
                raise HTTPException(404, "Không tìm thấy tài liệu.")
            changed = True
        if changed:
            state.index, state.signature = None, None
        # Nếu rebuild lỗi, SQLite vẫn giữ bản đã commit và index trong RAM bị vô hiệu hóa.
        state.index, state.passages, state.signature = pipeline.sync_index(
            connection, state.model, state.index, state.signature
        )
        if operation == "add":
            document = next(item for item in database.list_documents(connection) if item["id"] == doc_id)
            logger.info("Document %s %s", doc_id, "added" if added else "duplicate")
            return {"document": document, "duplicate": not added, "notices": notices}
        logger.info("Document %s deleted", document_id)


@app.get("/api/documents", response_model=list[DocumentResponse])
def list_documents():
    # Chỉ đọc SQLite: không cần đợi khóa đang giữ suốt một lượt sinh câu trả lời.
    with closing(database.open_database(initialize=False)) as connection:
        return database.list_documents(connection)


@app.post("/api/documents", response_model=UploadResponse)
async def upload_document(request: Request, file: UploadFile = File(...)):
    try:
        filename = Path((file.filename or "").replace("\\", "/")).name
        if not filename or len(filename) > 255 or any(ord(char) < 32 for char in filename):
            raise HTTPException(422, "Tên tài liệu không hợp lệ.")
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".docx", ".txt"}:
            raise HTTPException(415, "Chỉ nhận PDF, DOCX và TXT UTF-8.")
        data = await file.read(config.MAX_UPLOAD_BYTES + 1)
        if not data or len(data) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File trống hoặc vượt giới hạn upload.")
        if suffix == ".pdf" and b"%PDF-" not in data[:1024]:
            raise HTTPException(415, "Nội dung không phải PDF.")
        if suffix == ".docx" and not data.startswith(b"PK\x03\x04"):
            raise HTTPException(415, "Nội dung không phải DOCX.")
        async with request.app.state.rag_lock:
            return await run_in_threadpool(document_operation, request.app.state, "add", filename, data)
    finally:
        await file.close()


@app.delete("/api/documents/{document_id}", status_code=204)
async def delete_document(document_id: RecordId, request: Request):
    async with request.app.state.rag_lock:
        await run_in_threadpool(document_operation, request.app.state, "delete", document_id=document_id)
    return Response(status_code=204)


def prepare_chat(state, body: ChatRequest, perf=None):
    started = perf_counter()
    with closing(database.open_database(initialize=False)) as connection:
        # Một worker, mọi thay đổi tài liệu đều giữ rag_lock và cập nhật/vô hiệu hóa index.
        # Không đọc và băm lại toàn bộ kho cho mỗi lượt chat khi snapshot RAM còn hợp lệ.
        if state.index is None:
            recovery_started = perf_counter()
            state.index, state.passages, state.signature = pipeline.sync_index(connection, state.model)
            pipeline.perf_stage(perf, "Index recovery (includes corpus SQL)", recovery_started)
        sql_started = perf_counter()
        conversation_id = body.conversation_id
        if conversation_id is None:
            conversation_id = database.create_conversation(connection, body.question)
        elif connection.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone() is None:
            raise HTTPException(404, "Không tìm thấy hội thoại.")
        history = database.conversation_history(connection, conversation_id)
        pipeline.perf_stage(perf, "SQLite conversation lookup/history", sql_started)
    if config.PERFORMANCE_LOGGING:
        logger.info("ChatPrepare chunks=%d history_messages=%d duration_ms=%.1f",
                    len(state.passages), len(history), (perf_counter() - started) * 1000)
    return conversation_id, history


def persist_result(conversation_id: int, question: str, result: dict, perf=None):
    started = perf_counter()
    with closing(database.open_database(initialize=False)) as connection:
        database.save_turn(connection, conversation_id, question, result)
    pipeline.perf_stage(perf, "Response persistence", started)


def finish_performance(perf):
    if perf is None:
        return
    status = perf["status"]
    if status == "completed" and perf.get("early_refusal"):
        status = "early_refusal (LLM skipped)"
    logger.info("[PERF][%s] Request ended: %s; total processing: %.3f s",
                perf["id"], status, perf_counter() - perf["started"])
    if perf["stages"]:
        stage, elapsed = max(perf["stages"].items(), key=lambda item: item[1])
        logger.info("[PERF][%s] Slowest completed backend stage: %s (%.2f ms)",
                    perf["id"], stage, elapsed)


@app.post("/api/chat", response_model=ChatResponse, responses={
    200: {"content": {"text/event-stream": {}}, "description": "JSON hoặc SSE khi stream=true"},
})
async def chat(body: ChatRequest, request: Request):
    state = request.app.state
    perf = None
    if config.PERFORMANCE_LOGGING:
        perf = {"id": uuid4().hex[:8], "started": perf_counter(), "stages": {}, "status": "cancelled"}
        logger.info("[PERF][%s] Chat request started", perf["id"])
    if not body.stream:
        queued_at = perf_counter()
        try:
            async with state.rag_lock:
                pipeline.perf_stage(perf, "Queue wait", queued_at)
                conversation_id, history = await run_in_threadpool(prepare_chat, state, body, perf)
                result = await run_in_threadpool(
                    pipeline.answer_question, body.question, state.model, state.index, state.passages, history, perf=perf
                )
                response = ChatResponse(conversation_id=conversation_id, **result, saved=False)
                saved = not result["truncated"] and not await request.is_disconnected()
                if saved:
                    await run_in_threadpool(persist_result, conversation_id, body.question, result, perf)
                if perf is not None:
                    perf["status"] = "truncated" if result["truncated"] else ("completed" if saved else "cancelled")
                return response.model_copy(update={"saved": saved})
        except Exception:
            if perf is not None:
                perf["status"] = "error"
            raise
        finally:
            finish_performance(perf)

    async def events():
        generator = None
        conversation_id = None
        queued_at = perf_counter()
        # Khóa xuyên suốt stream: tuần tự hóa lượt chat, embeddings và thay đổi FAISS.
        try:
            async with state.rag_lock:
                pipeline.perf_stage(perf, "Queue wait", queued_at)
                if config.PERFORMANCE_LOGGING:
                    logger.info("ChatQueue wait_ms=%.1f", (perf_counter() - queued_at) * 1000)
                try:
                    conversation_id, history = await run_in_threadpool(prepare_chat, state, body, perf)
                    metadata = StreamEvent(type="metadata", conversation_id=conversation_id)
                    yield f"event: metadata\ndata: {metadata.model_dump_json(exclude_unset=True)}\n\n"
                    generator = pipeline.answer_events(
                        body.question, state.model, state.index, state.passages, history, perf=perf
                    )
                    while True:
                        if await request.is_disconnected():
                            return
                        event = await run_in_threadpool(next, generator, None)
                        if event is None:
                            raise RuntimeError("Pipeline kết thúc sớm.")
                        if await request.is_disconnected():
                            return
                        if event["type"] == "done":
                            result = {key: event[key] for key in ("answer", "sources", "truncated")}
                            response = ChatResponse(conversation_id=conversation_id, **result, saved=False)
                            saved = not result["truncated"]
                            if saved:
                                await run_in_threadpool(persist_result, conversation_id, body.question, result, perf)
                            response = response.model_copy(update={"saved": saved})
                            message = StreamEvent(type="done", result=response)
                            if perf is not None:
                                perf["status"] = "truncated" if result["truncated"] else "completed"
                        else:
                            message = StreamEvent.model_validate(event)
                        yield f"event: {message.type}\ndata: {message.model_dump_json(exclude_unset=True)}\n\n"
                        if message.type == "done":
                            return
                except (OSError, ValueError, RuntimeError, sqlite3.Error, HTTPException) as exc:
                    if perf is not None:
                        perf["status"] = "error"
                    logger.error("Chat stream failed for conversation %s", conversation_id, exc_info=exc)
                    if isinstance(exc, HTTPException):
                        detail = exc.detail
                    elif type(exc) is ValueError:
                        detail = str(exc)
                    elif isinstance(exc, RuntimeError):
                        detail = str(exc)
                    else:
                        detail = "Sinh câu trả lời thất bại; lượt chưa hoàn tất không được lưu."
                    message = StreamEvent(type="error", conversation_id=conversation_id, detail=detail)
                    yield f"event: error\ndata: {message.model_dump_json(exclude_unset=True)}\n\n"
                finally:
                    if generator is not None:
                        # Đóng HTTP stream kể cả khi ASGI hủy lượt do client rời đi.
                        with CancelScope(shield=True):
                            await run_in_threadpool(generator.close)
        except Exception:
            if perf is not None:
                perf["status"] = "error"
            raise
        finally:
            finish_performance(perf)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/conversations", response_model=list[ConversationSummary])
def list_conversations():
    with closing(database.open_database(initialize=False)) as connection:
        return database.list_conversations(connection)


@app.get("/api/conversations/{conversation_id}", response_model=ConversationResponse)
def get_conversation(conversation_id: RecordId):
    with closing(database.open_database(initialize=False)) as connection:
        result = database.get_conversation(connection, conversation_id)
    if result is None:
        raise HTTPException(404, "Không tìm thấy hội thoại.")
    return result


@app.delete("/api/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: RecordId, request: Request):
    async with request.app.state.rag_lock:
        def remove():
            with closing(database.open_database(initialize=False)) as connection:
                return database.delete_conversation(connection, conversation_id)
        deleted = await run_in_threadpool(remove)
    if not deleted:
        raise HTTPException(404, "Không tìm thấy hội thoại.")
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn

    if config.API_HOST not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Medly chỉ chạy trên địa chỉ loopback local.")
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT, workers=1)
