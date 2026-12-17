# MediRAG

## Giới thiệu MediRAG

Trợ lý tra cứu kiến thức y tế tiếng Việt chạy Local AI, dành cho học tập AI Engineering và portfolio.

## Chức năng hiện tại

- Chat React với streaming, nguồn mở rộng, sao chép, dừng nhận và lịch sử SQLite qua API.
- Upload/kéo thả PDF, DOCX, TXT tối đa 20 MiB; xem và xóa tài liệu có xác nhận.
- FastAPI hỗ trợ multi-turn giới hạn; E5 + FAISS tìm kiếm, Qwen3 tổng hợp câu trả lời.
- SQLite lưu text, metadata và lượt hỏi–đáp hoàn tất; FAISS được khôi phục/rebuild khi cần.
- CLI M1–M2 vẫn được giữ; chưa có OCR, đăng nhập, frontend cloud hoặc đánh giá tự động.

## Technology Stack

React, TypeScript, Vite, CSS, Lucide React, react-markdown; Inter được đóng gói local qua Fontsource.
Python 3.12, FastAPI, Uvicorn, Pydantic, sqlite3, Sentence Transformers, FAISS CPU, NumPy,
PyMuPDF, python-docx, Ollama (`qwen3:4b`, embedding `intfloat/multilingual-e5-small`).

## RAG Pipeline

Tài liệu → đọc/làm sạch → chunk theo token có overlap → SQLite → E5 → FAISS.
Câu hỏi + chủ đề lượt trước → retrieval → context + lịch sử giới hạn → Ollama → câu trả lời + nguồn.
Lịch sử chỉ giúp hiểu câu hỏi nối tiếp, không phải nguồn kiến thức y tế.
Cấu hình AI/RAG/API tại `backend/config.py`; Vite proxy `/api` tại `frontend/vite.config.ts`.

## Setup Backend

Windows 10/11 x64, Python 3.12 x64, RAM khuyến nghị 16 GB; mở PowerShell ở thư mục gốc dự án.
Bỏ qua bước tạo venv/tải model nếu đã chuẩn bị; chỉ cài thêm requirements khi nâng từ M3.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Cài/mở [Ollama Windows](https://ollama.com/download/windows), mở PowerShell mới, tải model lần đầu:

```powershell
$llmModel = .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; print(config.LLM_MODEL)"
ollama pull $llmModel
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; from sentence_transformers import SentenceTransformer; SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE, trust_remote_code=False); print('Embedding cached.')"
```

## Setup Frontend

Cài Node.js 22.12+ (hoặc 20.19+); từ thư mục gốc dự án:

```powershell
Set-Location frontend
npm.cmd install
```

Dependencies và font cần mạng khi setup; giao diện không dùng CDN/dịch vụ bên ngoài khi chạy.

## Cách chạy ứng dụng

Cửa sổ PowerShell thứ nhất, ở thư mục gốc dự án:

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe backend\main.py
```

Ollama phải đang chạy; nếu chưa chạy nền, mở riêng `ollama serve`.
Cửa sổ PowerShell thứ hai, ở thư mục `frontend`:

```powershell
npm.cmd run dev
```

Mở `http://127.0.0.1:5173`. Backend: `http://127.0.0.1:8000`; Swagger: `/docs` trên cổng 8000.
Vite proxy `/api` đến backend. Nếu đổi cổng, cập nhật proxy và CORS trong cấu hình tương ứng.
Swagger dùng tài nguyên CDN riêng; frontend React không phụ thuộc Swagger hoặc CDN đó.
Chọn **Quản lý tài liệu** để nhập file; kho API ban đầu trống, không tự nhập mẫu CLI.
Chat dùng POST SSE với `metadata`, `sources`, `token`, `done`, `error`; lịch sử luôn đọc từ backend.
Dừng nhận chỉ hủy kết nối trình duyệt, không bảo đảm backend đã dừng sinh; có thể đọc lại lịch sử.
Câu trả lời `saved=false` hoặc chưa hoàn tất được ghi rõ là tạm thời, không ghép thành lịch sử đã lưu.
CLI: `.\.venv\Scripts\python.exe backend\cli.py`; `/add "tai lieu.pdf"`, `/list`, `/delete ID`, `exit`.
Demo M1: thêm `--sample`. Không chạy API và CLI cùng lúc trên cùng kho dữ liệu; backend dùng một worker local.
Dữ liệu ở `backend/storage/`, không đưa lên Git; sao lưu SQLite khi ứng dụng đã đóng, giữ file gốc riêng.
Chưa kiểm chứng hoạt động end-to-end, hiển thị trên trình duyệt, hiệu năng hoặc chất lượng trả lời thực tế.

## Nguồn dữ liệu và lưu ý y tế

Chỉ nhập tài liệu đáng tin cậy và có quyền sử dụng; không dùng dữ liệu bệnh nhân thật.
TXT cần UTF-8; chưa có OCR. DOCX đọc thân/bảng cấp đầu; PDF phức tạp có thể sai thứ tự text.
PDF dùng vị trí trang thật, DOCX/TXT không tự gán trang; nguồn trong lịch sử là snapshot lúc trả lời.
Mẫu CLI M1: CDC, [Rửa Tay](https://stacks.cdc.gov/view/cdc/132186), 14/09/2021, Public Domain,
[PDF một trang](https://stacks.cdc.gov/view/cdc/132186/cdc_132186_DS1.pdf), do CDC phát triển và cung cấp miễn phí.
Việc sử dụng không hàm ý CDC/HHS/Chính phủ Hoa Kỳ bảo trợ MediRAG; xem [điều kiện sử dụng](https://www.cdc.gov/other/agencymaterials.html).
Kho trống được báo thiếu thông tin; prompt yêu cầu từ chối khi context thiếu nhưng LLM vẫn có thể sai.
Similarity không phải xác suất đúng. Thông tin không thay thế tư vấn y tế hoặc chỉ định điều trị cá nhân.
