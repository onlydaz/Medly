# MediRAG

## Giới thiệu dự án

Trợ lý tra cứu kiến thức y tế tiếng Việt chạy local, dành cho học tập AI Engineering và portfolio.

## Chức năng hiện tại

- API FastAPI và CLI dùng chung pipeline; hỏi đáp có nguồn và số trang PDF thật.
- Upload/nhập, liệt kê, xóa PDF/DOCX/TXT; nhận diện file trùng bằng SHA-256.
- SQLite lưu tài liệu, chunks và hội thoại; FAISS lưu đĩa, rebuild khi thiếu/không khớp.
- API hỗ trợ multi-turn (mặc định 3 lượt, tối đa 2000 ký tự lịch sử) và SSE streaming.
- Chỉ lưu lượt hỏi–đáp hoàn tất; lỗi, ngắt stream hoặc câu trả lời bị cắt không lưu thành lượt hoàn chỉnh.
- CLI giữ chế độ tài liệu M2 và demo CDC M1; chưa có frontend, OCR hoặc authentication.

## Technology Stack

Python 3.12, FastAPI, Uvicorn, Pydantic, python-multipart, sqlite3, NumPy, FAISS CPU,
Sentence Transformers (`multilingual-e5-small`), PyMuPDF, python-docx, Ollama (`qwen3:4b`).

## RAG Pipeline

Tài liệu → đọc/làm sạch → chunk có overlap → SQLite → E5 → FAISS.
Câu hỏi + chủ đề lượt trước → retrieval → context + lịch sử giới hạn → Ollama → câu trả lời + nguồn.
Lịch sử chỉ giúp hiểu câu hỏi nối tiếp; không phải nguồn kiến thức y tế.
Cấu hình tập trung tại `backend/config.py`; chunk size tính cả prefix và special tokens.

## Yêu cầu môi trường

Windows 10/11 x64, Python 3.12 x64, PowerShell, [Ollama](https://ollama.com/download/windows).
Khuyến nghị RAM 16 GB; embedding chạy CPU. Cần Internet để setup và tải model lần đầu.
Backend chỉ bind loopback, một worker; không chạy API và CLI cùng lúc trên cùng kho dữ liệu.
CORS chỉ cho frontend `http://localhost:5173` và `http://127.0.0.1:5173` mặc định.
Hiệu năng, chất lượng trả lời và hoạt động end-to-end chưa được kiểm chứng thực tế.

## Setup và cách chạy

Mở PowerShell tại thư mục gốc dự án; bỏ qua tạo venv/tải model nếu đã chuẩn bị ở M1–M2.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Cài/mở Ollama bằng installer chính thức, mở lại PowerShell để nhận PATH, rồi tải model lần đầu:

```powershell
ollama --version
$llmModel = .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; print(config.LLM_MODEL)"
ollama pull $llmModel
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; from sentence_transformers import SentenceTransformer; SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE, trust_remote_code=False); print('Embedding cached.')"
```

Nếu Ollama chưa chạy nền, chạy `ollama serve` trong cửa sổ riêng. Backend không tự tải model.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe backend\main.py
```

Backend: `http://127.0.0.1:8000`; Swagger UI: `http://127.0.0.1:8000/docs`.
Swagger UI tải tài nguyên giao diện từ CDN; API vẫn chạy local nếu CDN không truy cập được.

| Method | Endpoint | Chức năng |
| --- | --- | --- |
| GET | `/api/health` | Backend, embedding/index và Ollama/model |
| POST | `/api/chat` | JSON hoặc SSE |
| POST / GET | `/api/documents` | Upload (multipart field `file`) / danh sách |
| DELETE | `/api/documents/{id}` | Xóa tài liệu/chunks, giữ file gốc |
| GET | `/api/conversations` | Danh sách hội thoại |
| GET / DELETE | `/api/conversations/{id}` | Chi tiết / xóa hội thoại |

Chat body: `{"question":"Cần rửa tay thế nào?","conversation_id":null,"stream":false}`.
Dùng ID trả về cho lượt tiếp; `stream:true` trả SSE `metadata`, `sources`, `token`, `done` hoặc `error`.
Mỗi event có JSON data; token chứa `delta`, done chứa `result` (có `saved`, `truncated`).
Lỗi sau khi stream mở được báo qua event `error`; hội thoại tạo mới có thể còn rỗng nếu lượt thất bại.
Upload tối đa 20 MiB; POST cần Content-Length (không nhận chunked body). Không lưu raw upload.

CLI: `.\.venv\Scripts\python.exe backend\cli.py`; dùng `/add "duong dan.pdf"`, `/list`, `/delete ID`, `exit`.
Demo M1: `.\.venv\Scripts\python.exe backend\cli.py --sample`.
Dữ liệu ở `backend/storage/`, bị loại khỏi Git; sao lưu SQLite khi backend/CLI đã đóng, giữ file gốc riêng.
Nếu rebuild index lỗi, dữ liệu SQLite đã commit được giữ; lượt hỏi sau sẽ kiểm tra lại index.

## Nguồn dữ liệu và lưu ý y tế

Chỉ dùng tài liệu đáng tin cậy, có quyền sử dụng; không nhập dữ liệu bệnh nhân thật.
TXT cần UTF-8; PDF scan/trang không có text bị bỏ qua; DOCX/TXT không tự gán số trang.
DOCX đọc thân và bảng cấp đầu; PDF nhiều cột/bảng có thể sai thứ tự, cần đối chiếu bản gốc.
Mẫu M1: CDC, [Rửa Tay](https://stacks.cdc.gov/view/cdc/132186), 14/09/2021,
[PDF một trang](https://stacks.cdc.gov/view/cdc/132186/cdc_132186_DS1.pdf), Public Domain.
Tài liệu do CDC phát triển và cung cấp miễn phí; việc sử dụng không hàm ý CDC/HHS/Chính phủ Hoa Kỳ bảo trợ MediRAG.
Xem [điều kiện sử dụng CDC](https://www.cdc.gov/other/agencymaterials.html).
Kho trống được báo thiếu thông tin; prompt yêu cầu từ chối khi context thiếu nhưng LLM vẫn có thể sai.
Nguồn là chunk truy xuất thực; lịch sử giữ snapshot nguồn kể cả sau khi tài liệu bị xóa.
Similarity không phải xác suất đúng. Công cụ không thay thế bác sĩ hoặc chỉ định điều trị cá nhân.
