import { memo, useCallback, useEffect, useId, useRef, useState } from 'react';
import { BookOpen, Check, ChevronDown, Copy, FileText, HeartPulse, LoaderCircle, RefreshCw, Send, Square } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import type { ReactNode } from 'react';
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

// Transform only Markdown text nodes; leave links, code and raw HTML untouched.
interface MarkdownNode {
  type: string;
  value?: string;
  url?: string;
  children?: MarkdownNode[];
}

function citationPlugin(ids: Set<string>) {
  return () => (tree: MarkdownNode) => {
    function visit(node: MarkdownNode) {
      if (!node.children || ['link', 'linkReference', 'code', 'inlineCode', 'html'].includes(node.type)) return;
      node.children = node.children.flatMap((child) => {
        if (child.type !== 'text' || !child.value) { visit(child); return [child]; }
        const parts: MarkdownNode[] = [];
        let offset = 0;
        for (const match of child.value.matchAll(/\[([0-9]+)\]/g)) {
          if (!ids.has(match[1])) continue;
          const start = match.index!;
          if (start > offset) parts.push({ type: 'text', value: child.value.slice(offset, start) });
          parts.push({ type: 'link', url: `#citation-${match[1]}`, children: [{ type: 'text', value: match[0] }] });
          offset = start + match[0].length;
        }
        if (offset < child.value.length) parts.push({ type: 'text', value: child.value.slice(offset) });
        return parts;
      });
    }
    visit(tree);
  };
}

// Không parse lại Markdown của mọi tin nhắn đã lưu khi chỉ có một token mới.
const MarkdownAnswer = memo(function MarkdownAnswer({ content, items, onCitation }: {
  content: string; items: Source[]; onCitation: (id: number) => void;
}) {
  const ids = new Set(items.filter((item) => Number.isInteger(item.citation_id) && item.citation_id! > 0)
    .map((item) => String(item.citation_id)));
  return <div className="markdown"><ReactMarkdown skipHtml components={{
    img: ({ alt }) => <span>{alt ? `[Hình ảnh: ${alt}]` : '[Hình ảnh]'}</span>,
    a: ({ href, children }) => {
      const id = href?.startsWith('#citation-') ? href.slice('#citation-'.length) : '';
      if (ids.has(id)) return <button type="button" className="inline-citation"
        aria-label={`Mở nguồn tham khảo ${id}`} onClick={() => onCitation(Number(id))}>{children}</button>;
      if (href?.startsWith('#citation-')) return <span>{children}</span>;
      return <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>;
    },
  }} remarkPlugins={[citationPlugin(ids)]}>{content}</ReactMarkdown></div>;
});

const AnswerSources = memo(function AnswerSources({ items, onExpand, selected }: {
  items: Source[]; onExpand: () => void; selected: { id: number } | null;
}) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!selected) return;
    setOpen(true);
  }, [selected]);
  useEffect(() => {
    if (!open || !selected) return;
    const source = panel.current?.querySelector<HTMLDetailsElement>(`[data-citation-id="${selected.id}"]`);
    if (source) {
      source.open = true;
      source.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      source.querySelector('summary')?.focus({ preventScroll: true });
    }
  }, [open, selected]);
  if (!items.length) return null;
  return <>
    <button className="sources-toggle" aria-expanded={open} aria-controls={panelId} onClick={() => {
      setOpen(!open);
      if (!open) onExpand();
    }}>
      <BookOpen size={14} />Tài liệu đã tra cứu ({items.length})<ChevronDown size={14} />
    </button>
    <div className="sources" id={panelId} ref={panel} hidden={!open}>
      {open && <>
        <p className="sources-note">Các đoạn đã tra cứu không bảo đảm hỗ trợ câu trả lời. Hãy đối chiếu từng trích dẫn với nội dung nguồn.</p>
        {items.map((source) => <details className="source" data-citation-id={source.citation_id ?? undefined}
          key={`${source.document_id}-${source.id}`} onToggle={(event) => {
          if (event.currentTarget.open) onExpand();
        }}>
          <summary><FileText size={15} /><span>{source.citation_id != null && `[${source.citation_id}] `}{source.filename}{source.page !== null && <small>Trang {source.page}</small>}</span><ChevronDown size={15} /></summary>
          <p>{source.text}</p>
        </details>)}
      </>}
    </div>
  </>;
});

function AnswerContent({ content, items, onExpand, children }: {
  content: string; items: Source[]; onExpand: () => void; children: ReactNode;
}) {
  const [selected, setSelected] = useState<{ id: number } | null>(null);
  const onCitation = useCallback((id: number) => { onExpand(); setSelected({ id }); }, [onExpand]);
  return <>
    {content && <MarkdownAnswer content={content} items={items} onCitation={onCitation} />}
    <div className="answer-actions">
      {children}
      <AnswerSources items={items} onExpand={onExpand} selected={selected} />
    </div>
  </>;
}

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
      <div className="assistant-body"><p className="message-author"><HeartPulse className="brand-icon" size={20} aria-hidden="true" />Medly</p>
        {generating && !content && <p className="thinking" role="status"><LoaderCircle size={16} className="spin" />
          {props.pending?.phase === 'generating' ? 'Đang trả lời…' : 'Đang tìm tài liệu…'}
        </p>}
        {(content || items.length > 0) && <AnswerContent content={displayContent} items={items} onExpand={pauseFollow}>
          {content && <button className="copy-button" onClick={() => void copyAnswer(id, displayContent)} aria-label="Sao chép câu trả lời">
            {copied === id ? <Check size={14} /> : <Copy size={14} />}{copied === id ? 'Đã sao chép' : 'Sao chép'}
          </button>}
        </AnswerContent>}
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
            <h1>Medly — Trợ lý kiến thức y tế</h1>
            <p className="welcome-tagline">Medical knowledge, simplified.</p>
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
          aria-label="Câu hỏi cho Medly" placeholder="Nhập câu hỏi của bạn..."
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
