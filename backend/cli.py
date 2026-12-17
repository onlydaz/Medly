r"""Chạy: .\.venv\Scripts\python.exe backend\cli.py [--sample]"""

import argparse
import logging
import sqlite3
import sys


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="MediRAG — Document RAG CLI")
    parser.add_argument("--sample", action="store_true", help="Demo M1 với mẫu CDC, không dùng SQLite")
    arguments = parser.parse_args()
    print("MediRAG — Document RAG CLI")
    print("Tra cứu kiến thức; không thay thế bác sĩ. Mỗi câu hỏi độc lập.")
    print("Đang load embedding local...")
    connection = None
    index, passages, signature = None, [], None
    try:
        import database
        from pipeline import answer_question, build_index, ingest_document, initialize, load_passages, sync_index

        model = initialize()
        if arguments.sample:
            passages = load_passages()
            index = build_index(model, passages)
        else:
            connection = database.open_database()
    except ImportError as exc:
        print(f"Không load được dependency: {exc}. Xem setup trong README.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"Không thể khởi động: {exc}", file=sys.stderr)
        return 1

    try:
        if connection is not None:
            try:
                print("Đang kiểm tra/khôi phục index từ SQLite...")
                index, passages, signature = sync_index(connection, model)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                print(f"Chưa sẵn sàng hỏi đáp: {exc}\nVẫn có thể /list, /add, /delete; SQLite không bị xóa.",
                      file=sys.stderr)
        print("Chế độ mẫu CDC (M1)." if arguments.sample else "Chế độ tài liệu đã nhập (M2).")
        print('Lệnh: /add "đường dẫn", /list, /delete ID, /help, exit hoặc quit.\n')
        while True:
            question = input("Bạn: ").strip()
            if question.lower() in {"exit", "quit"}:
                return 0
            if not question:
                continue
            parts = question.split(maxsplit=1)
            command = parts[0].lower()
            argument = parts[1].strip() if len(parts) == 2 else ""
            try:
                if command == "/help":
                    print('/add "C:\\tai lieu\\huong dan.pdf" — nhập PDF/DOCX/TXT')
                    print("/list — danh sách và ID | /delete ID — xóa bản đã nhập, giữ file gốc")
                    print("Hoặc nhập câu hỏi tiếng Việt; exit/quit để thoát.\n")
                    continue
                if command in {"/add", "/list", "/delete"} and arguments.sample:
                    print("Chạy CLI không có --sample để quản lý tài liệu.\n")
                    continue
                if command == "/list":
                    documents = database.list_documents(connection)
                    if not documents:
                        print("Kho tài liệu trống. Dùng /add để nhập tài liệu.")
                    for document in documents:
                        print(f"[{document['id']}] {document['filename']} | {document['chunk_count']} chunks "
                              f"| nhập lúc {document['added_at']}\n  {document['source_path']}")
                    print()
                    continue
                if command == "/add":
                    # Giữ nguyên backslash của đường dẫn Windows; không dùng shlex POSIX.
                    if len(argument) >= 2 and argument[0] == argument[-1] and argument[0] in {'"', "'"}:
                        argument = argument[1:-1]
                    if not argument:
                        raise ValueError('Cú pháp: /add "đường dẫn tài liệu"')
                    document_id, added, notices = ingest_document(connection, model, argument)
                    for notice in notices:
                        print(notice)
                    if not added:
                        print(f"File trùng nội dung đã nhập, ID {document_id}; không nhập lại.\n")
                        continue
                    print(f"Đã lưu tài liệu ID {document_id} vào SQLite. Đang cập nhật index...")
                    index, signature = None, None
                    index, passages, signature = sync_index(connection, model)
                    print(f"Index sẵn sàng với {len(passages)} chunks.\n")
                    continue
                if command == "/delete":
                    if not argument.isdecimal() or not 1 <= int(argument) <= 2**63 - 1:
                        raise ValueError("Cú pháp: /delete ID (số nguyên dương lấy từ /list).")
                    if not database.delete_document(connection, int(argument)):
                        print("Không tìm thấy ID tài liệu.\n")
                        continue
                    print("Đã xóa bản nhập và chunks khỏi SQLite; giữ nguyên file gốc. Đang cập nhật index...")
                    index, signature = None, None
                    index, passages, signature = sync_index(connection, model)
                    print(f"Index sẵn sàng với {len(passages)} chunks.\n")
                    continue
                if question.startswith("/"):
                    print("Lệnh không hợp lệ. Nhập /help để xem cách dùng.\n")
                    continue
                if connection is not None:
                    # Đọc snapshot mới để không trả nguồn từ index cũ sau lỗi cập nhật.
                    index, passages, signature = sync_index(connection, model, index, signature)
                result = answer_question(question, model, index, passages)
                print(f"\nMediRAG: {result['answer']}")
                if result["truncated"]:
                    print("[Câu trả lời chạm giới hạn token và có thể chưa đầy đủ.]")
                if result["sources"]:
                    print("\nĐoạn tham khảo được truy xuất (cần đối chiếu với câu trả lời):")
                for source in result["sources"]:
                    page = f" — trang PDF {source['page']}" if source["page"] is not None else ""
                    print(f"\n[chunk {source['id']}] {source['filename']}{page}")
                    if "source_path" in source:
                        print(f"Tài liệu ID {source['document_id']}: {source['source_path']}")
                    else:
                        print(f"{source['title']} | {source['publisher']} | {source['published_date']}")
                        print(f"Nguồn: {source['url']}\nPDF: {source['pdf_url']}#page={source['page']}")
                    print(source["text"])
                print()
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                print(f"Không hoàn tất thao tác: {exc}", file=sys.stderr)
                if connection is not None:
                    print("Các thay đổi đã báo lưu vào SQLite vẫn được giữ. Index được kiểm tra lại khi hỏi tiếp.\n",
                          file=sys.stderr)
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (EOFError, KeyboardInterrupt):
        print("\nĐã thoát MediRAG.")
