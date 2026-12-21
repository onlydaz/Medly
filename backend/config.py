"""Cấu hình duy nhất của MediRAG. Đường dẫn độc lập với thư mục chạy."""

from pathlib import Path

LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_CHECK_TIMEOUT = 5
OLLAMA_TIMEOUT = 60  # Giới hạn chờ một lần đọc từ Ollama, kể cả trước token đầu.
OLLAMA_GENERATION_TIMEOUT = 180  # Deadline tổng; được kiểm tra giữa các dòng NDJSON.
KEEP_ALIVE = "10m"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_MAX_TOKENS = 512
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

SAMPLE_PASSAGES_PATH = Path(__file__).resolve().parent / "sample_passages.json"
STORAGE_DIR = Path(__file__).resolve().parent / "storage"
DATABASE_PATH = STORAGE_DIR / "medirag.sqlite3"
INDEX_PATH = STORAGE_DIR / "chunks.faiss"
# CHUNK_SIZE tính cả passage prefix và special tokens; overlap là token nội dung.
CHUNK_SIZE = 256
CHUNK_OVERLAP = 40
TOP_K = 3
# None tắt filtering; ngưỡng 0.85 gây từ chối sớm sai 1/20 câu trên evaluation M7.
# Cosine cao không bảo đảm có bằng chứng trả lời; không hiệu chỉnh bằng tập evaluation.
MIN_RETRIEVAL_SCORE = None
MAX_QUESTION_CHARS = 1000
NUM_CTX = 4096
NUM_PREDICT = 256
# Ước lượng theo ký tự Unicode, không coi từng byte UTF-8 là một token Qwen.
PROMPT_CHARS_PER_TOKEN = 2
# Dự phòng riêng cho chat template và sai số ước lượng.
PROMPT_MARGIN = 128
TEMPERATURE = 0

API_HOST = "127.0.0.1"
API_PORT = 8000
PERFORMANCE_LOGGING = True
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
MAX_CHAT_BODY_BYTES = 16 * 1024
HISTORY_TURNS = 3
HISTORY_MAX_CHARS = 2000
