import { memo, useCallback, useEffect, useId, useRef, useState } from 'react';
import { BookOpen, Check, ChevronDown, Copy, FileText, LoaderCircle, RefreshCw, Send, Square } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import type { Message, PendingTurn, Source } from '../types';

interface Props {
  conversationId: number | null;
  messages: Message[];
  pending: PendingTurn | null;
  busy: boolean;
  loading: boolean;
  error: string;
  onSend: (question: string) => Promise<void>;
  onStop: () => void;
  onDocuments: () => void;
  onReload: () => void;
}

// Không parse lại Markdown của mọi tin nhắn đã lưu khi chỉ có một token mới.
const MarkdownAnswer = memo(function MarkdownAnswer({ content }: { content: string }) {
  return <div className="markdown"><ReactMarkdown skipHtml components={{
    img: ({ alt }) => <span>{alt ? `[Hình ảnh: ${alt}]` : '[Hình ảnh]'}</span>,
    a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>,
  }}>{content}</ReactMarkdown></div>;
});

const AnswerSources = memo(function AnswerSources({ items, onExpand }: { items: Source[]; onExpand: () => void }) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  if (!items.length) return null;
  return <>
    <button className="sources-toggle" aria-expanded={open} aria-controls={panelId} onClick={() => {
      setOpen(!open);
      if (!open) onExpand();
    }}>
      <BookOpen size={14} />Nguồn tham khảo ({items.length})<ChevronDown size={14} />
    </button>
    <div className="sources" id={panelId} hidden={!open}>
      {open && <>
        {items.map((source) => <details className="source" key={`${source.document_id}-${source.id}`} onToggle={(event) => {
          if (event.currentTarget.open) onExpand();
        }}>
          <summary><FileText size={15} /><span>{source.filename}{source.page !== null && <small>Trang {source.page}</small>}</span><ChevronDown size={15} /></summary>
          <p>{source.text}</p>
        </details>)}
      </>}
    </div>
  </>;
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
  const previousConversation = useRef(props.conversationId);
  const streaming = props.pending?.status === 'streaming';
  const pauseFollow = useCallback(() => { follow.current = false; setAtBottom(false); }, []);

  useEffect(() => {
    // Metadata cấp ID cho lượt đầu đang chạy không phải là chuyển hội thoại.
    if (previousConversation.current === props.conversationId) return;
    const assignedId = previousConversation.current === null && props.conversationId !== null && streaming;
    previousConversation.current = props.conversationId;
    if (assignedId) return;
    follow.current = true; setAtBottom(true);
    if (scrollArea.current) scrollArea.current.scrollTop = scrollArea.current.scrollHeight;
  }, [props.conversationId, streaming]);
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

  function answer(id: string, content: string, items: Source[], generating = false) {
    // Chỉ đổi cách trình bày hai thông báo cố định; giữ nguyên nội dung y tế và dữ liệu đã lưu.
    const displayContent = content === 'Không đủ thông tin trong tài liệu để trả lời.'
      ? 'Tôi chưa tìm thấy thông tin này trong tài liệu. Bạn có thể bổ sung tài liệu hoặc hỏi cụ thể hơn.'
      : content === 'Không đủ thông tin: kho tài liệu đang trống. Hãy thêm tài liệu.'
        ? 'Bạn cần thêm tài liệu trước khi đặt câu hỏi.' : content;
    return <div className="assistant-message">
      <div className="assistant-body"><p className="message-author">MediRAG</p>
        {displayContent && <MarkdownAnswer content={displayContent} />}
        {generating && !content && <p className="thinking" role="status"><LoaderCircle size={16} className="spin" />
          {props.pending?.phase === 'generating' ? 'Đang trả lời…' : 'Đang tìm tài liệu…'}
        </p>}
        {(content || (!generating && items.length > 0)) && <div className="answer-actions">
          {content && <button className="copy-button" onClick={() => void copyAnswer(id, displayContent)} aria-label="Sao chép câu trả lời">
            {copied === id ? <Check size={14} /> : <Copy size={14} />}{copied === id ? 'Đã sao chép' : 'Sao chép'}
          </button>}
          {!generating && <AnswerSources items={items} onExpand={pauseFollow} />}
        </div>}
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
            <h1>Bạn muốn tìm hiểu gì về sức khỏe?</h1>
            <button className="text-button" disabled={props.busy} onClick={props.onDocuments}><FileText size={16} />Thêm tài liệu</button>
          </section> : <>
            {props.messages.map((message) => message.role === 'user'
              ? <div className="user-message" key={message.id}><p>{message.content}</p></div>
              : <div key={message.id}>{answer(`saved-${message.id}`, message.content, message.sources)}</div>)}
            {props.pending && <div className="pending-turn">
              <div className="user-message"><p>{props.pending.question}</p></div>
              {answer('pending', props.pending.answer, props.pending.sources, streaming)}
              {props.pending.detail && <div className="turn-status" role="status">
                {props.pending.detail}
                {!streaming && props.pending.status !== 'syncing' && <button className="text-button" disabled={props.busy} onClick={props.onReload}><RefreshCw size={13} />Tải lại cuộc trò chuyện</button>}
              </div>}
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
      <form className="composer" onSubmit={(event) => { event.preventDefault(); submit(); }}>
        <textarea id="chat-input" ref={textarea} value={draft} rows={1} maxLength={1000} disabled={props.loading}
          aria-label="Câu hỏi cho MediRAG" placeholder="Nhập câu hỏi của bạn..."
          onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); submit(); }
          }} />
        <div className="composer-actions">
          {draft.length > 850 && <small>{draft.length}/1000</small>}
          {streaming ? <button className="send-button stop-button" type="button" onClick={props.onStop} aria-label="Dừng nhận câu trả lời" title="Dừng nhận câu trả lời"><Square size={15} fill="currentColor" /></button>
            : <button className="send-button" type="submit" disabled={!draft.trim() || props.busy} aria-label="Gửi câu hỏi">{props.busy ? <LoaderCircle size={18} className="spin" /> : <Send size={18} />}</button>}
        </div>
      </form>
      <p className="medical-note">Thông tin chỉ mang tính tham khảo, không thay thế tư vấn y tế.</p>
    </div>
  </>;
}
