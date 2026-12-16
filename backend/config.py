"""Cấu hình duy nhất của MediRAG M1. Đường dẫn độc lập với thư mục chạy."""

from pathlib import Path

LLM_MODEL = "qwen3:4b"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_CHECK_TIMEOUT = 10
OLLAMA_TIMEOUT = 180

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_MAX_TOKENS = 512
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

SAMPLE_PASSAGES_PATH = Path(__file__).resolve().parent / "sample_passages.json"
TOP_K = 3
MAX_QUESTION_CHARS = 1000
NUM_CTX = 4096
NUM_PREDICT = 512
TEMPERATURE = 0
THINK = False
STREAM = False
