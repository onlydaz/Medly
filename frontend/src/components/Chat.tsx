import { memo, useEffect, useRef, useState } from 'react';
import { BookOpen, Check, ChevronDown, Copy, FileText, LoaderCircle, RefreshCw, Send, ShieldCheck, Square, Stethoscope } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import type { Health, Message, PendingTurn, Source } from '../types';

interface Props {
  title: string;
  conversationId: number | null;
  messages: Message[];
  pending: PendingTurn | null;
  busy: boolean;
  loading: boolean;
  error: string;
  health: Health | null;
  onSend: (question: string) => Promise<void>;
  onStop: () => void;
  onDocuments: () => void;
  onReload: () => void;
}

const suggestions = ['Cần cọ tay trong bao lâu?', 'Khi nào cần rửa tay?', 'Nếu không có xà phòng và nước sạch thì làm gì?'];

// Không parse lại Markdown của mọi tin nhắn đã lưu khi chỉ có một token mới.
const MarkdownAnswer = memo(function MarkdownAnswer({ content }: { content: string }) {
  return <div className="markdown"><ReactMarkdown skipHtml components={{
    img: ({ alt }) => <span>{alt ? `[Hình ảnh: ${alt}]` : '[Hình ảnh]'}</span>,
    a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>,
  }}>{content}</ReactMarkdown></div>;
});

export default function Chat(props: Props) {
  const [draft, setDraft] = useState('');
  const [copied, setCopied] = useState<string | null>(null);
  const [copyError, setCopyError] = useState('');
  const [atBottom, setAtBottom] = useState(true);
  const scrollArea = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const streaming = props.pending?.status === 'streaming';

  useEffect(() => {
    follow.current = true; setAtBottom(true);
    if (scrollArea.current) scrollArea.current.scrollTop = scrollArea.current.scrollHeight;
  }, [props.conversationId]);
  useEffect(() => {
    if (follow.current && scrollArea.current) scrollArea.current.scrollTop = scrollArea.current.scrollHeight;
  }, [props.messages, props.pending, props.loading]);
  useEffect(() => {
    if (textarea.current) {
      textarea.current.style.height = 'auto';
      textarea.current.style.height = `${Math.min(textarea.current.scrollHeight, 180)}px`;
    }
  }, [draft]);
  useEffect(() => () => { if (copyTimer.current) clearTimeout(copyTimer.current); }, []);

  async function copyAnswer(id: string, content: string) {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(id); setCopyError('');
      if (copyTimer.current) clearTimeout(copyTimer.current);
      copyTimer.current = setTimeout(() => setCopied(null), 2000);
    } catch { setCopyError('Không sao chép được. Bạn có thể chọn văn bản và nhấn Ctrl+C.'); }
  }

  function sources(items: Source[]) {
    if (!items.length) return null;
    return <div className="sources"><p className="sources-label"><BookOpen size={14} />Đoạn tham khảo được truy xuất</p>
      {items.map((source) => <details className="source" key={`${source.document_id}-${source.id}`}>
        <summary><FileText size={15} /><span>{source.filename}<small>Tài liệu #{source.document_id} · Chunk #{source.id}{source.page !== null ? ` · Trang PDF ${source.page}` : ''}</small></span><ChevronDown size={15} /></summary>
        <p>{source.text}</p>
      </details>)}
      <p className="source-note">Đối chiếu đoạn nguồn với câu trả lời trước khi sử dụng.</p>
    </div>;
  }

  function answer(id: string, content: string, items: Source[]) {
    return <div className="assistant-message">
      <div className="assistant-avatar"><Stethoscope size={18} /></div>
      <div className="assistant-body"><p className="message-author">MediRAG</p>
        {content ? <MarkdownAnswer content={content} /> : <p className="thinking">{streaming ? <><LoaderCircle size={16} className="spin" />Đang tìm tài liệu và chuẩn bị câu trả lời…</> : 'Chưa nhận được nội dung câu trả lời.'}</p>}
        {sources(items)}
        {content && <button className="copy-button" onClick={() => void copyAnswer(id, content)} aria-label="Sao chép câu trả lời">
          {copied === id ? <Check size={14} /> : <Copy size={14} />}{copied === id ? 'Đã sao chép' : 'Sao chép'}
        </button>}
      </div>
    </div>;
  }

  function submit() {
    const question = draft.trim();
    if (!question || question.length > 1000 || props.busy) return;
    setDraft('');
    void props.onSend(question);
  }

  return <>
    <div className="chat-scroll" ref={scrollArea} onScroll={() => {
      const area = scrollArea.current;
      if (area) { const near = area.scrollHeight - area.scrollTop - area.clientHeight < 100; follow.current = near; setAtBottom(near); }
    }} aria-label="Nội dung cuộc trò chuyện" aria-busy={props.loading}>
      <div className="chat-content">
        {props.loading ? <div className="loading-state"><LoaderCircle size={22} className="spin" />Đang tải cuộc trò chuyện…</div>
          : props.messages.length === 0 && !props.pending ? <section className="welcome">
            <div className="welcome-mark"><Stethoscope size={34} strokeWidth={1.6} /></div>
            <p className="eyebrow">KIẾN THỨC CÓ NGUỒN · AI TRÊN MÁY CỦA BẠN</p>
            <h1>Hiểu thêm về sức khỏe,<br /><span>bắt đầu từ một câu hỏi.</span></h1>
            <p className="welcome-description">Tra cứu bằng tiếng Việt từ tài liệu của bạn.<br />MediRAG giúp tổng hợp câu trả lời và tìm lại đoạn tham khảo.</p>
            <button className="text-button" disabled={props.busy} onClick={props.onDocuments}><FileText size={16} />Thêm tài liệu để bắt đầu</button>
            <div className="suggestions-label">Gợi ý nếu bạn đã nhập tài liệu CDC “Rửa Tay”</div>
            <div className="suggestions">{suggestions.map((question) => <button disabled={props.busy} key={question} onClick={() => { setDraft(question); textarea.current?.focus(); }}><BookOpen size={18} /><span>{question}</span></button>)}</div>
          </section> : <>
            <h1 className="conversation-title">{props.title}</h1>
            {props.messages.map((message) => message.role === 'user'
              ? <div className="user-message" key={message.id}><p>{message.content}</p></div>
              : <div key={message.id}>{answer(`saved-${message.id}`, message.content, message.sources)}</div>)}
            {props.pending && <div className="pending-turn">
              <div className="user-message"><p>{props.pending.question}</p></div>
              {answer('pending', props.pending.answer, props.pending.sources)}
              <div className={`turn-status ${['error', 'stopped', 'unsaved'].includes(props.pending.status) ? 'turn-warning' : ''}`} role="status">
                {props.pending.status === 'streaming' ? <><LoaderCircle size={13} className="spin" />Đang nhận · chưa xác nhận lưu</>
                  : props.pending.status === 'syncing' ? 'Đang đọc lại lịch sử đã lưu…'
                    : props.pending.detail}
                {props.pending.status !== 'streaming' && props.pending.status !== 'syncing' && <button className="text-button" disabled={props.busy} onClick={props.onReload}><RefreshCw size={13} />Đọc lại lịch sử</button>}
              </div>
            </div>}
          </>}
        {props.error && <div className="error-banner" role="alert">{props.error}<button className="text-button" disabled={props.busy} onClick={props.onReload}>Thử tải lại</button></div>}
        {copyError && <p className="error-text" role="alert">{copyError}</p>}
      </div>
    </div>
    <div className="composer-area">
      {!atBottom && <button className="scroll-bottom" onClick={() => {
        follow.current = true; setAtBottom(true);
        scrollArea.current?.scrollTo({ top: scrollArea.current.scrollHeight, behavior: 'smooth' });
      }}><ChevronDown size={16} />Tin nhắn mới nhất</button>}
      {props.health && (!props.health.ollama_ready || !props.health.model_available) && <p className="runtime-warning">Ollama/model chưa sẵn sàng. Hãy kiểm tra Local AI trước khi hỏi đáp.</p>}
      <form className="composer" onSubmit={(event) => { event.preventDefault(); submit(); }}>
        <textarea id="chat-input" ref={textarea} value={draft} rows={1} maxLength={1000} disabled={props.loading}
          aria-label="Câu hỏi cho MediRAG" placeholder="Bạn muốn tìm hiểu điều gì từ tài liệu?"
          onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); submit(); }
          }} />
        <div className="composer-toolbar"><span><ShieldCheck size={14} />Tra cứu từ tài liệu của bạn</span><div className="composer-actions">
          {draft.length > 850 && <small>{draft.length}/1000</small>}
          {streaming ? <button className="send-button stop-button" type="button" onClick={props.onStop} aria-label="Dừng nhận câu trả lời" title="Dừng nhận trên giao diện"><Square size={16} fill="currentColor" /></button>
            : <button className="send-button" type="submit" disabled={!draft.trim() || props.busy} aria-label="Gửi câu hỏi">{props.busy ? <LoaderCircle size={18} className="spin" /> : <Send size={18} />}</button>}
        </div></div>
      </form>
      <p className="medical-note">MediRAG có thể trả lời sai. Thông tin không thay thế tư vấn y tế chuyên môn.</p>
    </div>
  </>;
}
