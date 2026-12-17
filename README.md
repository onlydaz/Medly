# MediRAG v1.0

## Giới thiệu dự án

Trợ lý tra cứu kiến thức y tế tiếng Việt chạy local, dành cho học AI Engineering và portfolio.
Source đã được rà soát tĩnh; chưa xác nhận runtime, độ ổn định hoặc chất lượng y tế.

## Features

- Chat React responsive, SSE streaming, Markdown an toàn; nguồn thu gọn cạnh nút sao chép, trạng thái tìm kiếm/sinh trả lời riêng.
- Upload/kéo thả, liệt kê, xóa PDF/DOCX/TXT tối đa 20 MiB; nhận diện file trùng bằng SHA-256.
- Multi-turn giới hạn; SQLite lưu các lượt hoàn tất và snapshot nguồn; FAISS lưu đĩa và tự khôi phục.
- CLI dùng chung RAG với API, có demo CDC; chưa có OCR, authentication hoặc evaluation tự động.

## Technology Stack

React, TypeScript, Vite, CSS, Lucide React, react-markdown, Inter local qua Fontsource.
Python, FastAPI, Pydantic, Uvicorn, sqlite3, FAISS CPU, NumPy, PyMuPDF, python-docx,
Sentence Transformers (`intfloat/multilingual-e5-small`) và Ollama (`qwen3:4b-instruct-2507-q4_K_M`).

## RAG Pipeline

Tài liệu → đọc/làm sạch → chunk theo token + overlap → SQLite → E5 → FAISS.
React → FastAPI → câu hỏi + chủ đề lượt trước → retrieval → prompt → Ollama → SSE + nguồn.
Lịch sử chỉ giúp hiểu câu hỏi nối tiếp, không phải nguồn kiến thức y tế.
Cấu hình tại `backend/config.py`: context 4096, đầu ra tối đa 256 token, temperature 0, keep_alive `10m`.
Ngân sách nội dung prompt 3712 token; ước lượng theo 2 ký tự Unicode/token, không phải số token Qwen chính xác.
Giữ câu hỏi và nguyên chunk nguồn; khi thiếu chỗ, bỏ lượt lịch sử cũ nhất rồi nguồn hạng thấp nhất.
Nếu câu hỏi và nguồn hạng cao nhất vẫn không vừa, báo thiếu ngân sách context; không cắt nguồn hoặc yêu cầu rút ngắn câu hỏi.

## Requirements

Windows 10/11 x64, Python 3.12 x64, Node.js 22.12+, [Ollama Windows](https://ollama.com/download/windows).
Laptop dự kiến: Ryzen 5 5600H, RAM 16 GB, GTX 1650 4 GB; embedding chạy CPU, chưa đo hiệu năng.
Cần mạng để setup/tải model lần đầu; frontend và model đã cache hoạt động local.
Chỉ một backend worker trên loopback; không chạy API và CLI đồng thời trên cùng kho dữ liệu.

## Setup

Cài Python, Node.js và Ollama; mở Ollama rồi mở PowerShell ở thư mục gốc dự án.
Bỏ qua tạo venv/tải model nếu đã chuẩn bị; cập nhật requirements khi thay đổi dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
$llmModel = .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; print(config.LLM_MODEL)"
ollama pull $llmModel
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; from sentence_transformers import SentenceTransformer; SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE, trust_remote_code=False); print('Embedding cached.')"
Push-Location frontend
npm.cmd install
Pop-Location
```

Font được đóng gói trong frontend; không cần CDN khi dùng giao diện React.
Giữ `package-lock.json` khi cài dependencies để tái sử dụng phiên bản đã resolve.

## Run

PowerShell thứ nhất, tại thư mục gốc dự án:

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe backend\main.py
```

Nếu Ollama chưa chạy nền, chạy `ollama serve` trong cửa sổ riêng.
PowerShell thứ hai, cũng bắt đầu ở thư mục gốc:

```powershell
Set-Location frontend
npm.cmd run dev
```

Giao diện: `http://127.0.0.1:5173`; API: `http://127.0.0.1:8000`; Swagger: cổng 8000, `/docs`.
Vite proxy `/api` đến backend; đổi cổng cần cập nhật proxy/CORS. Swagger riêng dùng CDN.
Nhập tài liệu qua **Quản lý tài liệu** trước khi hỏi; kho API không tự nhập mẫu CLI.
Dừng nhận hủy kết nối trình duyệt, không bảo đảm LLM đã dừng; đọc lại lịch sử để xác nhận dữ liệu đã lưu.
Lượt chưa hoàn tất hoặc `saved=false` không được hiển thị như lịch sử đã lưu; lỗi có thể để lại hội thoại rỗng.
Ollama chờ đọc tối đa 60 giây; deadline sinh 180 giây kiểm tra giữa các dòng (có thể cộng thời gian chờ đọc).
SSE giao diện tự ngắt nếu im lặng 90 giây hoặc quá 4 phút; upload/xóa có giới hạn chờ 5 phút.
Log có Embedding/Retrieval (ms), FirstToken từ đầu RAG (`ollama_ms` riêng), Generation tổng và timing gốc Ollama (ns).
`PromptBudget` ghi ngân sách, token ước lượng, số chunk/lịch sử giữ lại; `prompt_eval_count` từ Ollama giúp đối chiếu ước lượng.
`ChatQueue`/`ChatPrepare` ghi thời gian chờ/chuẩn bị; `Retrieval` ghi điểm cosine. `MIN_RETRIEVAL_SCORE=None` mặc định không lọc; chỉ đặt ngưỡng sau khi đối chiếu nguồn thực.
CLI: `.\.venv\Scripts\python.exe backend\cli.py`; `/add "tai lieu.pdf"`, `/list`, `/delete ID`, `exit`.
Demo mẫu: thêm `--sample`. Backend không tự tải model; POST API cần Content-Length.
SQLite tại `backend/storage/` là nguồn dữ liệu chính; FAISS có thể rebuild, không tự xóa tài liệu khi recovery lỗi.
Sao lưu SQLite khi ứng dụng đã đóng; giữ file gốc riêng vì upload chỉ lưu text/metadata, không lưu raw file.

## Nguồn dữ liệu và lưu ý y tế

Chỉ dùng tài liệu đáng tin cậy, có quyền sử dụng; không nhập dữ liệu bệnh nhân thật.
Mẫu CLI: CDC, [Rửa Tay](https://stacks.cdc.gov/view/cdc/132186), 14/09/2021,
[PDF một trang](https://stacks.cdc.gov/view/cdc/132186/cdc_132186_DS1.pdf), Public Domain, do CDC phát triển và cung cấp miễn phí.
Việc sử dụng không hàm ý CDC/HHS/Chính phủ Hoa Kỳ bảo trợ MediRAG; xem [điều kiện sử dụng](https://www.cdc.gov/other/agencymaterials.html).
TXT cần UTF-8; PDF scan cần OCR bên ngoài; DOCX chỉ đọc thân/bảng cấp đầu. Cần đối chiếu tài liệu phức tạp.
PDF dùng vị trí trang thật; DOCX/TXT không gán trang; nguồn lịch sử giữ snapshot kể cả khi tài liệu bị xóa.
Kho trống được báo thiếu thông tin; prompt yêu cầu từ chối khi context thiếu nhưng LLM vẫn có thể sai.
Similarity không phải xác suất đúng. Công cụ không thay thế bác sĩ hoặc chỉ định điều trị cá nhân.
