# Medly — Local Medical RAG Assistant

Trợ lý kiến thức y tế tiếng Việt sử dụng Retrieval-Augmented Generation (RAG), chạy hoàn toàn local và trả lời dựa trên tài liệu người dùng cung cấp.

Dự án cá nhân phục vụ học AI Engineering và portfolio.

## Tính năng

- Chat AI với streaming, Markdown và trích dẫn nguồn.
- Hỗ trợ hội thoại nhiều lượt.
- Nhập tài liệu PDF, DOCX, TXT và phát hiện file trùng.
- Quản lý tài liệu và lưu lịch sử hội thoại.
- Semantic Search với E5 Embedding và FAISS.
- CLI và công cụ đánh giá chất lượng RAG.
- Chạy offline sau khi cài đặt và tải model.

## Kiến trúc

```text
Document → Extraction → Chunking → Embedding → SQLite / FAISS

User Query → Retrieval → Context → LLM → Streaming Response
```

## Công nghệ

| Thành phần | Công nghệ |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI, Pydantic |
| Database | SQLite |
| Vector Search | FAISS IndexFlatIP |
| Embedding | Multilingual E5 Small |
| LLM | Qwen3 4B (Q4_K_M) |
| Inference | Ollama |
| Streaming | Server-Sent Events (SSE) |

## Cấu hình

- Embedding: `intfloat/multilingual-e5-small`
- LLM: `qwen3:4b-instruct-2507-q4_K_M`
- Chunk size: 256 tokens, overlap: 40 tokens.
- Retrieval: Top-K = 3.
- Context window: 4096 tokens.

Cấu hình tại `backend/config.py`.

## Cài đặt

Yêu cầu: Windows 10/11, Python 3.12, Node.js 22.12+ và [Ollama](https://ollama.com/download/windows).

Mở PowerShell tại thư mục gốc dự án:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
ollama pull qwen3:4b-instruct-2507-q4_K_M
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small', device='cpu', trust_remote_code=False)"
npm.cmd --prefix frontend ci
```

## Chạy ứng dụng

Khởi động Ollama nếu chưa chạy nền:

```powershell
ollama serve
```

Backend:

```powershell
.\.venv\Scripts\python.exe -X utf8 backend\main.py
```

Frontend:

```powershell
npm.cmd --prefix frontend run dev
```

- Web UI: http://127.0.0.1:5173
- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs