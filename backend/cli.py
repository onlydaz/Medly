r"""Chạy từ workspace: .\.venv\Scripts\python.exe backend\cli.py"""

import sys


def main() -> int:
    # Giữ dấu tiếng Việt khi xuất nội dung trên Windows hoặc chuyển hướng ra file.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    print("MediRAG — Local AI & Basic RAG (M1)")
    print("Tra cứu kiến thức từ tài liệu mẫu; không thay thế bác sĩ.")
    print("Đang kiểm tra Ollama, load embedding local và tạo index...")
    try:
        from pipeline import answer_question, initialize

        model, index, passages = initialize()
    except ImportError as exc:
        print(f"Thiếu hoặc không load được dependency: {exc}. Xem setup trong README.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Không thể khởi động: {exc}", file=sys.stderr)
        return 1

    print(f"Sẵn sàng với {len(passages)} đoạn mẫu. Mỗi câu hỏi độc lập, không lưu lịch sử.")
    print("Nhập exit hoặc quit để thoát.\n")
    while True:
        question = input("Bạn: ").strip()
        if question.lower() in {"exit", "quit"}:
            return 0
        if not question:
            continue
        try:
            result = answer_question(question, model, index, passages)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Không xử lý được câu hỏi: {exc}\n", file=sys.stderr)
            continue
        print(f"\nMediRAG: {result['answer']}")
        if result["truncated"]:
            print("[Câu trả lời đã chạm giới hạn token và có thể chưa đầy đủ.]")
        if result["sources"]:
            print("\nĐoạn tham khảo được truy xuất (không bảo đảm mọi đoạn đều hỗ trợ câu trả lời):")
        for source in result["sources"]:
            print(f"\n[{source['id']}] {source['title']} — trang PDF {source['page']}")
            print(f"Đơn vị: {source['publisher']} | Ngày: {source['published_date']}")
            print(f"Nguồn: {source['url']}")
            print(f"PDF: {source['pdf_url']}#page={source['page']}")
            print(source["text"])
        print()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (EOFError, KeyboardInterrupt):
        print("\nĐã thoát MediRAG.")
