# MediRAG — M1

RAG CLI tiếng Việt cho dự án học tập: E5 trên CPU → FAISS `IndexFlatIP` trong RAM → Qwen3 4B qua Ollama local. Trả câu trả lời và các đoạn tham khảo từ bốn đoạn mẫu CDC. Công cụ tra cứu kiến thức, không thay thế bác sĩ.

## Setup trên Windows

Yêu cầu: Windows 10/11 x64, Python 3.12 x64, PowerShell; có Internet để cài dependencies và tải model lần đầu. Cấu hình dự kiến: RAM 16 GB, GTX 1650 4 GB. Tốc độ và bộ nhớ chưa được đo.

Mở PowerShell tại thư mục dự án (workspace hiện tên `Medly`; tên ứng dụng là **MediRAG**). Không cần activate venv hoặc đổi Execution Policy:

```powershell
Set-Location 'C:\Users\Daz\Desktop\Medly'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Cài [Ollama cho Windows](https://ollama.com/download/windows) bằng installer chính thức, mở ứng dụng Ollama, rồi mở PowerShell mới để nhận PATH. Ollama dùng driver NVIDIA; Python chỉ dùng PyTorch CPU, không cần CUDA Toolkit cho M1. Xem [yêu cầu Windows/driver](https://docs.ollama.com/windows).

Chạy tại thư mục dự án để tải đúng model từ cấu hình:

```powershell
Set-Location 'C:\Users\Daz\Desktop\Medly'
ollama --version
$llmModel = .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; print(config.LLM_MODEL)"
ollama pull $llmModel
ollama list

# Chỉ lệnh này được phép tải embedding lần đầu; lưu vào cache Hugging Face của user.
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); import config; from sentence_transformers import SentenceTransformer; SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE, trust_remote_code=False); print('Embedding cached.')"
```

Nếu Ollama chưa chạy nền, mở một PowerShell riêng và chạy `ollama serve`; giữ cửa sổ đó mở. Không chạy thêm server nếu ứng dụng Ollama đã chiếm cổng 11434. Dữ liệu model nằm ngoài Git; tải lần đầu có thể tốn vài GB và mất thời gian.

## Chạy

```powershell
Set-Location 'C:\Users\Daz\Desktop\Medly'
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe backend\cli.py
```

Nhập `exit`, `quit`, Ctrl+C hoặc EOF để thoát. Mỗi câu hỏi độc lập. Ví dụ:

- `Cần cọ tay trong bao lâu?`
- `Khi nào cần rửa tay trước khi làm việc gì?`
- `Nếu không có xà phòng và nước sạch thì làm gì?`

Toàn bộ cấu hình ở `backend/config.py`: mặc định `qwen3:4b`, `intfloat/multilingual-e5-small`, `http://127.0.0.1:11434`, Top-K 3, context 4096, tối đa 512 token đầu ra, timeout 180 giây, tắt thinking và streaming. M1 dùng prefix E5 `query: ` / `passage: ` và vector L2-normalized `float32`. Không coi similarity là xác suất đúng. Văn bản vượt giới hạn embedding bị từ chối thay vì cắt âm thầm.

CLI kiểm tra model Ollama đã có, chỉ load embedding từ cache local và không tự tải model. Sau setup có thể chạy không Internet; Ollama vẫn cần chạy trên máy. Khi đổi model trong config, cần tự tải model mới. Không dùng model cloud hoặc địa chỉ dịch vụ từ xa.

## Source và dữ liệu

| File | Trách nhiệm |
| --- | --- |
| `backend/cli.py` | Khởi tạo, vòng lặp nhập, trình bày kết quả và lỗi |
| `backend/config.py` | Model, đường dẫn và tham số RAG |
| `backend/pipeline.py` | Đọc mẫu, embedding, FAISS, prompt và HTTP Ollama |
| `backend/sample_passages.json` | Bốn đoạn có ID, số trang PDF và metadata nguồn chung |
| `backend/requirements.txt` | Ba dependencies trực tiếp; PyTorch CPU cài riêng |
| `.gitignore` | Loại cache, weights, dữ liệu riêng và môi trường ảo khỏi Git |

Nguồn: CDC, **[Rửa Tay](https://stacks.cdc.gov/view/cdc/132186)**, ngày ghi trên bản lưu trữ 14/09/2021, [PDF gốc](https://stacks.cdc.gov/view/cdc/132186/cdc_132186_DS1.pdf). Metadata dùng tên file gốc mà CDC ghi nhận; URL tải có tên `cdc_132186_DS1.pdf`. Tài liệu có một trang không đánh số; `page: 1` là vị trí trang PDF. Các đoạn giữ nguyên nội dung, chỉ nối dòng và lặp tiêu đề chung để đọc độc lập.

Bản ghi CDC đánh dấu **Public Domain**. Tài liệu được CDC phát triển và cung cấp miễn phí tại website của cơ quan. Việc dùng tài liệu hoặc liên kết không hàm ý CDC, HHS hay Chính phủ Hoa Kỳ bảo trợ MediRAG. Xem [điều kiện sử dụng](https://www.cdc.gov/other/agencymaterials.html). Corpus là mẫu học tập từ bản lưu trữ, không phải bộ hướng dẫn y tế được cập nhật tự động. Không có dữ liệu bệnh nhân.

## Tự kiểm tra và giới hạn

Sau setup, tự chạy các câu hỏi trên và đối chiếu đoạn nguồn; hỏi thêm một câu ngoài corpus (ví dụ kiến thức về tiểu đường), một yêu cầu kê thuốc cá nhân, rồi thử câu rỗng và lệnh thoát. Kiểm tra lỗi khi Ollama tắt, khi tên model chưa được tải, và thử lại khi ngắt Internet. Mỗi lần chạy chỉ load embedding một lần và dựng index một lần; index mất khi thoát.

Chưa chạy ứng dụng hoặc test; mới kiểm tra tĩnh source và metadata dependency. Chưa xác nhận cài đặt dependencies/transitive dependencies, cache offline, độ trễ, VRAM, chất lượng retrieval hoặc mức tuân thủ prompt. Prompt yêu cầu báo thiếu thông tin và bỏ qua chỉ thị trong tài liệu nhưng không bảo đảm ngăn mọi hallucination/prompt injection. Các nguồn hiển thị là đoạn thực sự truy xuất, không phải xác nhận mọi phát biểu trong câu trả lời.

M1 chưa đọc PDF/DOCX/TXT, chưa lưu index/database, chưa có API/frontend, lịch sử, multi-turn, streaming hoặc đánh giá tự động. Nếu có lỗi DLL/import, kiểm tra Python x64, venv và dependency; nếu thiếu model/cache, thực hiện lại bước tải. Khi thay đổi Top-K/context, cần kiểm chứng lại độ dài prompt và bộ nhớ.
