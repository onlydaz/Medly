import { useEffect, useRef, useState } from 'react';
import type { DragEvent } from 'react';
import { CircleCheck, FileText, FolderOpen, LoaderCircle, RefreshCw, Trash2, Upload, X } from 'lucide-react';
import { errorText, request } from '../api';
import type { DocumentRecord, UploadResult } from '../types';

export default function Documents({ onClose }: { onClose: () => void }) {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [notices, setNotices] = useState<string[]>([]);
  const busyRef = useRef(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);

  async function load(signal?: AbortSignal) {
    setLoading(true);
    try {
      const result = await request<DocumentRecord[]>('/documents', { signal });
      if (!signal?.aborted) { setDocuments(result); setError(''); }
    } catch (cause) {
      if (!signal?.aborted) { setError(errorText(cause)); throw cause; }
    } finally { if (!signal?.aborted) setLoading(false); }
  }

  useEffect(() => {
    const controller = new AbortController();
    dialog.current?.showModal();
    void load(controller.signal).catch(() => undefined);
    return () => { controller.abort(); };
  }, []);

  async function upload(file?: File) {
    if (!file || busyRef.current || loading) return;
    if (!/\.(pdf|docx|txt)$/i.test(file.name)) { setError('Chỉ hỗ trợ file PDF, DOCX và TXT.'); return; }
    if (!file.size || file.size > 20 * 1024 * 1024) { setError('Chọn file có nội dung và không quá 20 MiB.'); return; }
    busyRef.current = true; setBusy(true); setError(''); setNotice(`Đang nhập ${file.name} và cập nhật index…`); setNotices([]);
    try {
      const form = new FormData();
      form.append('file', file);
      const result = await request<UploadResult>('/documents', { method: 'POST', body: form });
      setNotice(result.duplicate ? `Tài liệu đã có trong kho: ${result.document.filename}. Không nhập lại.`
        : `Đã nhập ${result.document.filename} · ${result.document.chunk_count} đoạn.`);
      setNotices(result.notices);
      await load();
    } catch (cause) {
      setNotice('');
      const message = `${errorText(cause)} Nếu backend đã commit, tài liệu có thể vẫn được giữ. Hãy tải lại danh sách.`;
      try { await load(); } catch { /* Giữ thông báo lỗi gốc. */ }
      setError(message);
    } finally { busyRef.current = false; setBusy(false); if (input.current) input.current.value = ''; }
  }

  async function remove(document: DocumentRecord) {
    if (busyRef.current || loading || !window.confirm(`Xóa “${document.filename}” khỏi kho tra cứu? File gốc không bị xóa.`)) return;
    busyRef.current = true; setBusy(true); setError(''); setNotice('Đang xóa và cập nhật index…'); setNotices([]);
    try {
      await request<void>(`/documents/${document.id}`, { method: 'DELETE' });
      setNotice(`Đã xóa ${document.filename} khỏi kho tra cứu.`);
      await load();
    } catch (cause) {
      setNotice('');
      const message = errorText(cause);
      try { await load(); } catch { /* Giữ lỗi thao tác. */ }
      setError(`${message} Hãy đối chiếu danh sách trước khi thử lại.`);
    } finally { busyRef.current = false; setBusy(false); }
  }

  function drop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault(); setDragging(false);
    if (event.dataTransfer.files.length !== 1) { setError('Vui lòng nhập từng tài liệu một.'); return; }
    void upload(event.dataTransfer.files[0]);
  }

  return <dialog ref={dialog} className="documents-dialog" aria-labelledby="documents-title"
    onCancel={(event) => { event.preventDefault(); if (!busyRef.current) onClose(); }}>
    <div className="documents-header"><div><p className="eyebrow">KHO KIẾN THỨC CỦA BẠN</p><h2 id="documents-title">Quản lý tài liệu</h2></div>
      <button className="icon-button" disabled={busy} onClick={onClose} aria-label="Đóng quản lý tài liệu"><X size={21} /></button></div>
    <p className="documents-description">Thêm tài liệu đáng tin cậy để MediRAG tìm kiếm và trả lời có căn cứ.</p>
    <div className={`dropzone ${dragging ? 'dragging' : ''} ${busy ? 'disabled' : ''}`}
      onDragOver={(event) => { event.preventDefault(); if (!busyRef.current && !loading) setDragging(true); }}
      onDragLeave={() => setDragging(false)} onDrop={drop}>
      <div className="upload-mark">{busy ? <LoaderCircle size={25} className="spin" /> : <Upload size={25} />}</div>
      <strong>Kéo tài liệu vào đây</strong><span>PDF, DOCX hoặc TXT · tối đa 20 MiB / file</span>
      <button className="secondary-button" disabled={busy || loading} onClick={() => input.current?.click()}><FolderOpen size={16} />Chọn tài liệu</button>
      <input ref={input} type="file" accept=".pdf,.docx,.txt" hidden disabled={busy || loading} onChange={(event) => void upload(event.target.files?.[0])} />
    </div>
    {notice && <p className="document-notice" role="status">{busy ? <LoaderCircle size={16} className="spin" /> : <CircleCheck size={16} />}{notice}</p>}
    {notices.map((item, index) => <p className="document-warning" key={index}>{item}</p>)}
    {error && <p className="error-banner" role="alert">{error}</p>}
    <div className="document-list-heading"><h3>Tài liệu đã nhập</h3><button className="text-button" disabled={busy || loading} onClick={() => void load().catch(() => undefined)}><RefreshCw size={14} />Tải lại</button></div>
    <div className="document-list" aria-busy={loading || busy}>
      {loading ? <p className="loading-state"><LoaderCircle size={18} className="spin" />Đang tải tài liệu…</p>
        : documents.length === 0 ? <div className="documents-empty"><FileText size={26} /><p>{error ? 'Chưa tải được danh sách tài liệu.' : 'Chưa có tài liệu nào.'}</p><span>Nhập một tài liệu để bắt đầu tra cứu.</span></div>
          : documents.map((document) => <div className="document-row" key={document.id}>
            <span className="document-icon"><FileText size={21} /></span><div><strong>{document.filename}</strong>
              <p>ID {document.id} · {document.chunk_count} đoạn · {new Date(document.added_at).toLocaleString('vi-VN')}</p></div>
            <button className="icon-button delete-document" disabled={busy || loading} onClick={() => void remove(document)} aria-label={`Xóa ${document.filename}`} title="Xóa tài liệu"><Trash2 size={17} /></button>
          </div>)}
    </div>
    <p className="documents-footnote">Chỉ nhập tài liệu bạn có quyền sử dụng. Không sử dụng dữ liệu bệnh nhân thật. PDF scan cần OCR bên ngoài ứng dụng.</p>
  </dialog>;
}
