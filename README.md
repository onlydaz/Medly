# MediRAG

## Giới thiệu dự án

Trợ lý tra cứu kiến thức y tế tiếng Việt chạy local, dành cho học tập AI Engineering và portfolio.

## Chức năng hiện tại

- Nhập, liệt kê, xóa tài liệu PDF, DOCX và TXT qua CLI; nhận diện file trùng bằng SHA-256.
- Làm sạch text, chia chunk theo token có overlap, hỏi đáp và hiển thị đoạn nguồn.
- PDF giữ số trang thật; DOCX/TXT không gán số trang. Chưa hỗ trợ OCR.
- SQLite lưu text/chunks và metadata; FAISS lưu trên đĩa, tự rebuild khi thiếu hoặc không khớp.
- Giữ demo mẫu CDC của M1 bằng `--sample`; mỗi câu hỏi độc lập, chưa có lịch sử hội thoại.

## Technology Stack

Python 3.12, sqlite3, Sentence Transformers (`multilingual-e5-small`), FAISS CPU, NumPy,
PyMuPDF, python-docx và Ollama (`qwen3:4b`). Không dùng API AI trả phí.

## RAG Pipeline

Tài liệu → đọc/làm sạch text → chunk có overlap → SQLite → E5 → FAISS.
Câu hỏi → E5 → Top-K chunks → context → Ollama → câu trả lời + nguồn từ metadata.
Cấu hình tập trung tại `backend/config.py`; `CHUNK_SIZE` tính cả prefix và special tokens.
Thay đổi chunk size/overlap áp dụng cho tài liệu nhập mới, không tự chia lại dữ liệu đã lưu.

## Yêu cầu môi trường

Windows 10/11 x64, Python 3.12 x64, PowerShell và [Ollama](https://ollama.com/download/windows).
Khuyến nghị RAM 16 GB; GPU NVIDIA phù hợp giúp chạy LLM nhanh hơn, embedding chạy CPU.
Cần Internet để cài dependencies/tải model lần đầu; sau đó dùng model local đã cache.
Hiệu năng, chất lượng trả lời và hoạt động end-to-end chưa được kiểm chứng thực tế.

## Setup và cách chạy

Mở PowerShell tại thư mục gốc dự án. Nếu đã có `.venv` từ M1, bỏ qua bước tạo lại.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Cài Ollama bằng installer chính thức, mở Ollama, rồi mở lại PowerShell để nhận PATH.
Tải model lần đầu (bỏ qua nếu đã tải ở M1):

```powershell
ollama --version
$llmModel = .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; print(config.LLM_MODEL)"
ollama pull $llmModel
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; from sentence_transformers import SentenceTransformer; SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE, trust_remote_code=False); print('Embedding cached.')"
```

Nếu Ollama chưa chạy nền, chạy `ollama serve` trong cửa sổ riêng. CLI không tự tải model.
Nhập/xóa/liệt kê tài liệu chỉ cần embedding đã cache; hỏi đáp có dữ liệu cần Ollama đang chạy.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe backend\cli.py
```

Trong CLI, thay đường dẫn ví dụ bằng file của bạn (đường dẫn tương đối tính từ thư mục chạy):

```text
/add "C:\tai lieu\huong dan.pdf"
/add "C:\tai lieu\ghi chu.docx"
/add "C:\tai lieu\kien thuc.txt"
/list
Tài liệu nói gì về cách rửa tay?
/delete 1
exit
```

`/delete ID` xóa bản nhập/chunks, giữ nguyên file gốc. `/help` hiển thị các lệnh.
Chạy demo M1: `.\.venv\Scripts\python.exe backend\cli.py --sample`.
Dữ liệu nằm ở `backend/storage/` (tạo khi chạy, không đưa lên Git); sao lưu SQLite khi CLI đã đóng.
SQLite chứa text và metadata, không sao chép file gốc; giữ bản gốc riêng để đối chiếu.
Index lỗi được tái tạo từ SQLite, không xóa tài liệu. Nếu rebuild thất bại, dữ liệu đã lưu vẫn còn.

## Nguồn dữ liệu và lưu ý y tế

Chỉ nhập tài liệu đáng tin cậy, có quyền sử dụng; không dùng dữ liệu bệnh nhân thật.
TXT phải là UTF-8; PDF scan/trang không có text bị bỏ qua và được thông báo.
DOCX đọc phần thân và bảng cấp đầu; chưa đọc header/footer, textbox hoặc bảng lồng nhau.
Trích xuất PDF nhiều cột/bảng có thể sai thứ tự; luôn đối chiếu file gốc.
Mẫu M1: CDC, [Rửa Tay](https://stacks.cdc.gov/view/cdc/132186), ngày 14/09/2021,
[PDF một trang](https://stacks.cdc.gov/view/cdc/132186/cdc_132186_DS1.pdf), Public Domain.
Tài liệu do CDC phát triển, có miễn phí tại website CDC; việc sử dụng không hàm ý CDC/HHS/Chính phủ Hoa Kỳ bảo trợ MediRAG.
Xem [điều kiện sử dụng CDC](https://www.cdc.gov/other/agencymaterials.html).
Kho trống được báo thiếu thông tin; với context thiếu, prompt yêu cầu LLM từ chối nhưng vẫn có thể trả lời sai.
Nguồn hiển thị là các chunk thực sự truy xuất; similarity không phải xác suất câu trả lời đúng.
Công cụ không thay thế bác sĩ, không dùng để chẩn đoán hoặc chỉ định điều trị cá nhân.
