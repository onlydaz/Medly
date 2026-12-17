import { useEffect, useRef, useState } from 'react';
import { Menu, Stethoscope } from 'lucide-react';
import { errorText, request, streamChat } from './api';
import type { ChatResult, Conversation, ConversationSummary, Health, Message, PendingTurn } from './types';
import Sidebar from './components/Sidebar';
import Chat from './components/Chat';
import Documents from './components/Documents';

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState('');
  const [healthVersion, setHealthVersion] = useState(0);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [historyError, setHistoryError] = useState('');
  const [historyLoading, setHistoryLoading] = useState(true);
  const [conversationId, setConversationId] = useState<number | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [pending, setPending] = useState<PendingTurn | null>(null);
  const [busy, setBusy] = useState(false);
  const [loadingConversation, setLoadingConversation] = useState(false);
  const [error, setError] = useState('');
  const [documentsOpen, setDocumentsOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const busyRef = useRef(false);
  const streamController = useRef<AbortController | null>(null);
  const activeId = useRef<number | null>(null);
  const historyRequest = useRef(0);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; streamController.current?.abort(); };
  }, []);

  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout>;
    let controller: AbortController;
    async function check() {
      controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 12000);
      try {
        const result = await request<Health>('/health', { signal: controller.signal });
        if (!disposed) { setHealth(result); setHealthError(''); }
      } catch {
        if (!disposed) { setHealth(null); setHealthError('Không kết nối được backend'); }
      } finally {
        clearTimeout(timeout);
        if (!disposed) timer = setTimeout(check, 20000);
      }
    }
    void check();
    return () => { disposed = true; clearTimeout(timer); controller?.abort(); };
  }, [healthVersion]);

  async function refreshConversations(signal?: AbortSignal) {
    const version = ++historyRequest.current;
    try {
      const result = await request<ConversationSummary[]>('/conversations', { signal });
      if (mounted.current && version === historyRequest.current) { setConversations(result); setHistoryError(''); }
    } catch (cause) {
      if (!signal?.aborted && mounted.current && version === historyRequest.current) setHistoryError(errorText(cause));
    } finally {
      if (mounted.current && version === historyRequest.current) setHistoryLoading(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    void refreshConversations(controller.signal);
    return () => controller.abort();
  }, []);

  function newConversation() {
    if (busyRef.current) return;
    activeId.current = null;
    setConversationId(null); setMessages([]); setPending(null); setError(''); setSidebarOpen(false);
  }

  async function selectConversation(id: number) {
    if (busyRef.current) return;
    busyRef.current = true; setBusy(true); setLoadingConversation(true); setError('');
    setSidebarOpen(false);
    try {
      const conversation = await request<Conversation>(`/conversations/${id}`);
      activeId.current = conversation.id;
      setConversationId(conversation.id); setMessages(conversation.messages); setPending(null);
    } catch (cause) { setError(errorText(cause)); }
    finally { busyRef.current = false; setBusy(false); setLoadingConversation(false); }
  }

  async function deleteConversation(id: number) {
    if (busyRef.current || !window.confirm('Xóa cuộc trò chuyện này và toàn bộ tin nhắn đã lưu?')) return;
    busyRef.current = true; setBusy(true);
    try {
      await request<void>(`/conversations/${id}`, { method: 'DELETE' });
      if (activeId.current === id) {
        activeId.current = null;
        setConversationId(null); setMessages([]); setPending(null); setError('');
      }
      await refreshConversations();
    } catch (cause) { setHistoryError(errorText(cause)); }
    finally { busyRef.current = false; setBusy(false); }
  }

  async function syncCurrentConversation() {
    const id = activeId.current;
    if (id === null) return;
    const conversation = await request<Conversation>(`/conversations/${id}`);
    if (mounted.current) { setMessages(conversation.messages); setPending(null); }
  }

  async function reloadSaved() {
    if (busyRef.current) return;
    busyRef.current = true; setBusy(true); setError('');
    try { await syncCurrentConversation(); await refreshConversations(); }
    catch (cause) { setError(errorText(cause)); }
    finally { busyRef.current = false; setBusy(false); }
  }

  async function send(question: string) {
    if (busyRef.current) return;
    busyRef.current = true; setBusy(true); setError('');
    const controller = new AbortController();
    streamController.current = controller;
    setPending({ question, answer: '', sources: [], status: 'streaming' });
    let result: ChatResult | null = null;
    let streamError = '';
    try {
      await streamChat(question, activeId.current, controller.signal, (event) => {
        if (!mounted.current) return;
        if (event.type === 'metadata') {
          activeId.current = event.conversation_id;
          setConversationId(event.conversation_id);
        } else if (event.type === 'sources') {
          setPending((turn) => turn ? { ...turn, sources: event.sources } : null);
        } else if (event.type === 'token') {
          setPending((turn) => turn ? { ...turn, answer: turn.answer + event.delta } : null);
        } else if (event.type === 'done') {
          result = event.result;
          activeId.current = event.result.conversation_id;
          setConversationId(event.result.conversation_id);
          setPending({ question, answer: event.result.answer, sources: event.result.sources,
            status: event.result.saved ? 'syncing' : 'unsaved',
            detail: event.result.truncated ? 'Câu trả lời bị cắt do giới hạn token. Lượt này chưa được lưu.'
              : event.result.saved ? undefined : 'Backend chưa lưu lượt này vào lịch sử.' });
        } else if (event.type === 'error') {
          if (event.conversation_id != null) {
            activeId.current = event.conversation_id; setConversationId(event.conversation_id);
          }
          streamError = event.detail;
          setPending((turn) => turn ? { ...turn, status: 'error', detail: event.detail } : null);
        }
      });
      // Đọc lại SQLite thay vì tự thêm tin nhắn vào lịch sử trên client.
      const completed = result as ChatResult | null;
      if (completed?.saved) {
        try { await syncCurrentConversation(); }
        catch (cause) {
          setPending((turn) => turn ? { ...turn, status: 'sync-error',
            detail: `Backend báo đã lưu nhưng chưa tải lại được lịch sử. ${errorText(cause)}` } : null);
        }
      } else if (!completed && !streamError) {
        throw new Error('Không nhận được kết quả hoàn tất.');
      }
    } catch (cause) {
      const stopped = controller.signal.aborted;
      if (mounted.current) setPending((turn) => turn ? { ...turn, status: stopped ? 'stopped' : 'error',
        detail: stopped ? 'Đã dừng nhận trên giao diện. Backend có thể vẫn đang xử lý; lượt này chưa được xác nhận đã lưu.'
          : `${errorText(cause)} Có thể kiểm tra lại lịch sử đã lưu.` } : null);
    } finally {
      streamController.current = null;
      if (mounted.current) {
        await refreshConversations();
        busyRef.current = false; setBusy(false); setHealthVersion((value) => value + 1);
      }
    }
  }

  const title = conversations.find((item) => item.id === conversationId)?.title ?? 'Cuộc trò chuyện mới';
  return <div className="app-shell" onKeyDown={(event) => { if (event.key === 'Escape') setSidebarOpen(false); }}>
    <a className="skip-link" href="#chat-input">Đến ô nhập câu hỏi</a>
    {sidebarOpen && <button className="sidebar-backdrop" aria-label="Đóng thanh bên" onClick={() => setSidebarOpen(false)} />}
    <Sidebar open={sidebarOpen} conversations={conversations} activeId={conversationId} busy={busy}
      health={health} healthError={healthError} historyLoading={historyLoading} historyError={historyError}
      onNew={newConversation} onSelect={selectConversation} onDelete={deleteConversation}
      onDocuments={() => { if (!busyRef.current) { setDocumentsOpen(true); setSidebarOpen(false); } }}
      onRetryHistory={() => void refreshConversations()} onRetryHealth={() => setHealthVersion((value) => value + 1)}
      onClose={() => setSidebarOpen(false)} />
    <main className="main-panel">
      <header className="topbar">
        <button className="icon-button mobile-menu" aria-label="Mở thanh bên" aria-controls="sidebar" aria-expanded={sidebarOpen} onClick={() => setSidebarOpen(true)}><Menu size={20} /></button>
        <div className="topbar-title"><Stethoscope size={21} /><div><strong>MediRAG</strong><span>{health?.llm_model ?? 'Chưa xác định model'} · Local AI</span></div></div>
        <span className="local-label">Dữ liệu trên máy của bạn</span>
      </header>
      <Chat title={title} conversationId={conversationId} messages={messages} pending={pending} busy={busy} loading={loadingConversation}
        error={error} health={health} onSend={send} onStop={() => streamController.current?.abort()}
        onDocuments={() => setDocumentsOpen(true)} onReload={reloadSaved} />
    </main>
    {documentsOpen && <Documents onClose={() => { setDocumentsOpen(false); setHealthVersion((value) => value + 1); }} />}
  </div>;
}
