"""SQLite là nguồn dữ liệu chính; chỉ cache index mới có thể tự tái tạo."""

import sqlite3

import config


def open_database() -> sqlite3.Connection:
    config.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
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


def add_document(connection: sqlite3.Connection, path, digest: str, chunks: list[dict]) -> int:
    """Document và toàn bộ chunks cùng commit hoặc cùng rollback."""
    with connection:
        cursor = connection.execute(
            "INSERT INTO documents (sha256, filename, source_path, chunk_size, chunk_overlap) "
            "VALUES (?, ?, ?, ?, ?)",
            (digest, path.name, str(path), config.CHUNK_SIZE, config.CHUNK_OVERLAP),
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
