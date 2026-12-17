import { FileText, MessageSquare, Plus, RefreshCw, Stethoscope, Trash2, X } from 'lucide-react';
import type { ConversationSummary, Health } from '../types';

interface Props {
  open: boolean;
  conversations: ConversationSummary[];
  activeId: number | null;
  busy: boolean;
  health: Health | null;
  healthError: string;
  historyLoading: boolean;
  historyError: string;
  onNew: () => void;
  onDocuments: () => void;
  onSelect: (id: number) => void;
  onDelete: (id: number) => void;
  onRetryHistory: () => void;
  onRetryHealth: () => void;
  onClose: () => void;
}

export default function Sidebar(props: Props) {
  const { health } = props;
  const status = props.healthError ? 'Backend chưa kết nối' : !health ? 'Đang kiểm tra kết nối…'
    : !health.embedding_ready ? 'Embedding chưa sẵn sàng' : !health.index_ready ? 'Index cần khôi phục'
      : !health.ollama_ready ? 'Ollama chưa kết nối' : !health.model_available ? 'Chưa có model Ollama' : 'Local AI sẵn sàng';
  return <aside id="sidebar" className={`sidebar ${props.open ? 'is-open' : ''}`} aria-label="Điều hướng">
    <div className="sidebar-brand"><span className="brand-mark"><Stethoscope size={23} /></span><strong>MediRAG</strong>
      <button className="icon-button sidebar-close" aria-label="Đóng thanh bên" onClick={props.onClose}><X size={19} /></button></div>
    <button className="new-chat" disabled={props.busy} onClick={props.onNew}><Plus size={18} />Cuộc trò chuyện mới</button>
    <button className="nav-button" disabled={props.busy} onClick={props.onDocuments}><FileText size={18} />Quản lý tài liệu</button>
    <div className="history-heading"><span>Cuộc trò chuyện</span><button className="icon-button" title="Tải lại lịch sử" aria-label="Tải lại lịch sử" disabled={props.busy} onClick={props.onRetryHistory}><RefreshCw size={14} /></button></div>
    <div className="conversation-list" aria-busy={props.historyLoading}>
      {props.historyLoading && <p className="sidebar-note">Đang tải lịch sử…</p>}
      {props.historyError && <p className="sidebar-note error-text" role="alert">{props.historyError}</p>}
      {!props.historyLoading && !props.historyError && props.conversations.length === 0 && <p className="sidebar-note">Các cuộc trò chuyện của bạn sẽ xuất hiện ở đây.</p>}
      {props.conversations.map((conversation) => <div key={conversation.id} className={`conversation-row ${props.activeId === conversation.id ? 'active' : ''}`}>
        <button className="conversation-select" disabled={props.busy} onClick={() => props.onSelect(conversation.id)} aria-current={props.activeId === conversation.id ? 'page' : undefined} title={conversation.title}>
          <MessageSquare size={15} /><span>{conversation.title}</span>
        </button>
        <button className="icon-button conversation-delete" disabled={props.busy} onClick={() => props.onDelete(conversation.id)} title="Xóa hội thoại" aria-label={`Xóa hội thoại ${conversation.title}`}><Trash2 size={14} /></button>
      </div>)}
    </div>
    <div className="sidebar-footer">
      <div className="connection-status" role="status"><span className={`status-dot ${health?.status === 'ok' ? 'online' : props.healthError ? 'offline' : 'waiting'}`} /><span>{status}</span><button className="icon-button" aria-label="Kiểm tra lại Local AI" onClick={props.onRetryHealth}><RefreshCw size={14} /></button></div>
      <p>Tra cứu có nguồn. Sử dụng có trách nhiệm.</p>
    </div>
  </aside>;
}
