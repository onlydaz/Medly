import { useEffect, useRef } from 'react';
import { FileText, Plus, RefreshCw, Trash2, X } from 'lucide-react';
import type { ConversationSummary } from '../types';

interface Props {
  open: boolean;
  conversations: ConversationSummary[];
  activeId: number | null;
  busy: boolean;
  historyLoading: boolean;
  historyError: string;
  onNew: () => void;
  onDocuments: () => void;
  onSelect: (id: number) => void;
  onDelete: (id: number) => void;
  onRetryHistory: () => void;
  onClose: () => void;
}

export default function Sidebar(props: Props) {
  const closeButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!props.open) return;
    const previousFocus = document.activeElement;
    closeButton.current?.focus();
    return () => { if (previousFocus instanceof HTMLElement && previousFocus.isConnected) previousFocus.focus(); };
  }, [props.open]);
  return <aside id="sidebar" className={`sidebar ${props.open ? 'is-open' : ''}`} aria-label="Điều hướng" onKeyDown={(event) => {
    if (!props.open || event.key !== 'Tab') return;
    const buttons = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button:not(:disabled)'))
      .filter((button) => button.getClientRects().length > 0);
    const first = buttons[0];
    const last = buttons[buttons.length - 1];
    if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
    else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
  }}>
    <button ref={closeButton} className="icon-button sidebar-close" aria-label="Đóng menu" onClick={props.onClose}><X size={19} /></button>
    <button className="new-chat" disabled={props.busy} onClick={props.onNew}><Plus size={18} />Cuộc trò chuyện mới</button>
    <button className="nav-button" disabled={props.busy} onClick={props.onDocuments}><FileText size={18} />Tài liệu</button>
    <div className="history-heading"><span>Gần đây</span><button className="icon-button" title="Tải lại cuộc trò chuyện" aria-label="Tải lại cuộc trò chuyện" disabled={props.busy} onClick={props.onRetryHistory}><RefreshCw size={14} /></button></div>
    <div className="conversation-list" aria-busy={props.historyLoading}>
      {props.historyLoading && <p className="sidebar-note">Đang tải lịch sử…</p>}
      {props.historyError && <p className="sidebar-note error-text" role="alert">{props.historyError}</p>}
      {!props.historyLoading && !props.historyError && props.conversations.length === 0 && <p className="sidebar-note">Chưa có cuộc trò chuyện.</p>}
      {props.conversations.map((conversation) => <div key={conversation.id} className={`conversation-row ${props.activeId === conversation.id ? 'active' : ''}`}>
        <button className="conversation-select" disabled={props.busy} onClick={() => props.onSelect(conversation.id)} aria-current={props.activeId === conversation.id ? 'page' : undefined} title={conversation.title}>
          <span>{conversation.title}</span>
        </button>
        <button className="icon-button conversation-delete" disabled={props.busy} onClick={() => props.onDelete(conversation.id)} title="Xóa cuộc trò chuyện" aria-label={`Xóa cuộc trò chuyện ${conversation.title}`}><Trash2 size={14} /></button>
      </div>)}
    </div>
  </aside>;
}
