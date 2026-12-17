"""SQLite là nguồn dữ liệu chính; chỉ cache index mới có thể tự tái tạo."""

import json
import sqlite3

import config


def open_database(initialize: bool = True) -> sqlite3.Connection:
    config.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        if not initialize:
            return connection
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sha256 TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                source_path TEXT NOT NULL,
                added_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                chunk_size INTEGER NOT NULL,
                chunk_overlap INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL,
                page INTEGER CHECK (page IS NULL OR page > 0),
                text TEXT NOT NULL,
                UNIQUE(document_id, ordinal)
            );
            CREATE TABLE IF NOT EXISTS index_cache (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                signature TEXT NOT NULL,
                sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
            );
            CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, id);
        """)
        return connection
    except sqlite3.Error:
        connection.close()
        raise


def find_duplicate(connection: sqlite3.Connection, digest: str) -> dict | None:
    row = connection.execute(
        "SELECT id, filename FROM documents WHERE sha256 = ?", (digest,)
    ).fetchone()
    return dict(row) if row else None


def add_document(connection: sqlite3.Connection, path, digest: str, chunks: list[dict],
                 source_path: str | None = None) -> int:
    """Document và toàn bộ chunks cùng commit hoặc cùng rollback."""
    with connection:
        cursor = connection.execute(
            "INSERT INTO documents (sha256, filename, source_path, chunk_size, chunk_overlap) "
            "VALUES (?, ?, ?, ?, ?)",
            (digest, path.name, source_path or str(path), config.CHUNK_SIZE, config.CHUNK_OVERLAP),
        )
        document_id = cursor.lastrowid
        connection.executemany(
            "INSERT INTO chunks (document_id, ordinal, page, text) VALUES (?, ?, ?, ?)",
            [(document_id, number, chunk["page"], chunk["text"])
             for number, chunk in enumerate(chunks)],
        )
        connection.execute("DELETE FROM index_cache")
    return document_id


def list_documents(connection: sqlite3.Connection) -> list[dict]:
    return [dict(row) for row in connection.execute("""
        SELECT d.id, d.filename, d.source_path, d.added_at, COUNT(c.id) AS chunk_count
        FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
        GROUP BY d.id ORDER BY d.id
    """)]


def delete_document(connection: sqlite3.Connection, document_id: int) -> bool:
    """Chỉ xóa bản đã nhập và chunks; không đụng đến file gốc."""
    with connection:
        cursor = connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        if cursor.rowcount:
            connection.execute("DELETE FROM index_cache")
    return cursor.rowcount > 0


def load_chunks(connection: sqlite3.Connection) -> list[dict]:
    # Vị trí vector FAISS luôn ứng với chính danh sách ORDER BY c.id này.
    return [dict(row) for row in connection.execute("""
        SELECT c.id, c.document_id, c.ordinal, c.page, c.text,
               d.filename, d.filename AS title, d.source_path
        FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY c.id
    """)]


def create_conversation(connection: sqlite3.Connection, question: str) -> int:
    with connection:
        cursor = connection.execute("INSERT INTO conversations (title) VALUES (?)", (question[:80],))
    return cursor.lastrowid


def list_conversations(connection: sqlite3.Connection) -> list[dict]:
    return [dict(row) for row in connection.execute("""
        SELECT c.id, c.title, c.created_at, COUNT(m.id) AS message_count
        FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id
        GROUP BY c.id ORDER BY c.id DESC
    """)]


def get_conversation(connection: sqlite3.Connection, conversation_id: int) -> dict | None:
    row = connection.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    if row is None:
        return None
    messages = []
    for message in connection.execute(
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
    ):
        item = dict(message)
        item["sources"] = json.loads(item.pop("sources_json"))
        messages.append(item)
    return {**dict(row), "messages": messages}


def conversation_history(connection: sqlite3.Connection, conversation_id: int) -> list[dict]:
    rows = connection.execute(
        "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
        (conversation_id, config.HISTORY_TURNS * 2),
    ).fetchall()
    # Chỉ lấy trọn cặp user/assistant; bỏ lượt cũ nhất khi vượt ngân sách ký tự.
    history = [dict(row) for row in reversed(rows)]
    while history and sum(len(item["content"]) for item in history) > config.HISTORY_MAX_CHARS:
        history = history[2:]
    return history


def save_turn(connection: sqlite3.Connection, conversation_id: int, question: str, result: dict) -> None:
    """Chỉ gọi khi LLM hoàn tất; lưu cặp message trong một transaction ngắn."""
    if result["truncated"]:
        raise ValueError("Không lưu câu trả lời đã bị cắt ngắn như một lượt hoàn chỉnh.")
    with connection:
        connection.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'user', ?)",
            (conversation_id, question),
        )
        connection.execute(
            "INSERT INTO messages (conversation_id, role, content, sources_json) VALUES (?, 'assistant', ?, ?)",
            (conversation_id, result["answer"], json.dumps(result["sources"], ensure_ascii=False)),
        )


def delete_conversation(connection: sqlite3.Connection, conversation_id: int) -> bool:
    with connection:
        cursor = connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    return cursor.rowcount > 0
