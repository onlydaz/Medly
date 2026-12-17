"""Đọc tài liệu và chia đoạn theo token, không suy đoán số trang."""

from io import BytesIO
import re
import unicodedata

import pymupdf
from docx import Document
from docx.text.paragraph import Paragraph

import config


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "").replace("\u00ad", "")
    text = "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_text(data: bytes, suffix: str) -> tuple[list[dict], list[str]]:
    """Đọc đúng snapshot bytes dùng để tính hash. Page=None cho DOCX/TXT."""
    sections = []
    notices = []
    try:
        if suffix == ".pdf":
            with pymupdf.open(stream=data, filetype="pdf") as document:
                if document.needs_pass:
                    raise ValueError("PDF được bảo vệ bằng mật khẩu; hãy cung cấp bản có thể đọc.")
                empty_pages = []
                for number, page in enumerate(document, start=1):
                    text = clean_text(page.get_text("text", sort=True))
                    if text:
                        sections.append({"page": number, "text": text})
                    else:
                        empty_pages.append(number)
                if empty_pages:
                    notices.append(
                        "Không có text ở các trang PDF: " + ", ".join(map(str, empty_pages))
                        + ". Trang trắng/scan bị bỏ qua; M2 chưa có OCR."
                    )
        elif suffix == ".docx":
            document = Document(BytesIO(data))
            parts = []
            for block in document.iter_inner_content():
                if isinstance(block, Paragraph):
                    parts.append(block.text)
                else:
                    for row in block.rows:
                        parts.append("\t".join(cell.text for cell in row.cells))
            sections.append({"page": None, "text": clean_text("\n".join(parts))})
        elif suffix == ".txt":
            text = data.decode("utf-8-sig")
            if "\x00" in text:
                raise ValueError("TXT chứa ký tự NUL; hãy lưu lại dưới dạng UTF-8.")
            sections.append({"page": None, "text": clean_text(text)})
        else:
            raise ValueError("Chỉ hỗ trợ .pdf, .docx và .txt (UTF-8).")
    except UnicodeDecodeError as exc:
        raise ValueError("Không đọc được TXT; hãy lưu file bằng UTF-8.") from exc
    except Exception as exc:
        # Các parser dùng nhiều loại exception; lỗi đọc không được ghi vào SQLite.
        raise ValueError(f"Không đọc được tài liệu: {exc}") from exc
    sections = [section for section in sections if section["text"]]
    if not sections:
        raise ValueError("Tài liệu không có text có thể đọc. PDF scan cần OCR ngoài MediRAG.")
    return sections, notices


def chunk_sections(sections: list[dict], tokenizer, max_tokens: int) -> list[dict]:
    """Cắt theo offset ký tự gốc, kiểm tra lại token của prefix + chunk."""
    if not tokenizer.is_fast:
        raise ValueError("Chunking cần fast tokenizer có offset_mapping (E5 mặc định hỗ trợ).")
    if config.CHUNK_SIZE > max_tokens:
        raise ValueError(f"CHUNK_SIZE không được vượt {max_tokens} token của embedding model.")
    prefix_tokens = len(tokenizer(config.PASSAGE_PREFIX, add_special_tokens=True)["input_ids"])
    content_budget = config.CHUNK_SIZE - prefix_tokens
    if content_budget <= config.CHUNK_OVERLAP:
        raise ValueError("CHUNK_SIZE phải lớn hơn CHUNK_OVERLAP cộng token prefix/special tokens.")
    chunks = []
    for section in sections:
        text = section["text"]
        offsets = tokenizer(text, add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True)["offset_mapping"]
        start = 0
        while start < len(offsets):
            end = min(start + content_budget, len(offsets))
            while end > start:
                chunk = text[offsets[start][0]:offsets[end - 1][1]].strip()
                length = len(tokenizer(config.PASSAGE_PREFIX + chunk, add_special_tokens=True,
                                       truncation=False)["input_ids"])
                if chunk and length <= config.CHUNK_SIZE:
                    break
                end -= 1
            if end == start:
                raise ValueError("Không thể tạo chunk trong giới hạn token; hãy tăng CHUNK_SIZE.")
            chunks.append({"text": chunk, "page": section["page"]})
            if end == len(offsets):
                break
            start = max(start + 1, end - config.CHUNK_OVERLAP)
    if not chunks:
        raise ValueError("Không tạo được chunk nào từ tài liệu.")
    return chunks
