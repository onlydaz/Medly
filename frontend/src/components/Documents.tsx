import { useEffect, useRef, useState } from 'react';
import type { DragEvent } from 'react';
import { FileText, LoaderCircle, RefreshCw, Trash2, X } from 'lucide-react';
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
    setNotice(''); setNotices([]);
    if (!/\.(pdf|docx|txt)$/i.test(file.name)) { setError('Vui lòng chọn tài liệu PDF, DOCX hoặc TXT.'); return; }
    if (!file.size || file.size > 20 * 1024 * 1024) { setError('Tài liệu phải có nội dung và không lớn hơn 20 MB.'); return; }
    busyRef.current = true; setBusy(true); setError(''); setNotice(`Đang thêm ${file.name}…`);
    try {
      const form = new FormData();
      form.append('file', file);
      const result = await request<UploadResult>('/documents', { method: 'POST', body: form });
      setNotice(result.duplicate ? `Bạn đã thêm ${result.document.filename} trước đó.`
        : `Đã thêm ${result.document.filename}.`);
      setNotices(result.notices.map((item) => {
        const pages = item.match(/^Không có text ở các trang PDF: ([\d,\s]+)\./)?.[1];
        return pages ? `Chưa đọc được văn bản ở trang ${pages}. Vui lòng kiểm tra lại tài liệu.`
          : 'Một phần nội dung chưa đọc được. Vui lòng kiểm tra lại tài liệu.';
      }));
      await load();
    } catch (cause) {
      setNotice('');
      const message = `${errorText(cause)} Kiểm tra danh sách trước khi thêm lại tài liệu.`;
      try { await load(); } catch { /* Giữ thông báo lỗi gốc. */ }
      setError(message);
    } finally { busyRef.current = false; setBusy(false); if (input.current) input.current.value = ''; }
  }

  async function remove(document: DocumentRecord) {
    if (busyRef.current || loading || !window.confirm(`Xóa tài liệu “${document.filename}”? Tệp gốc vẫn được giữ nguyên.`)) return;
    busyRef.current = true; setBusy(true); setError(''); setNotice('Đang xóa tài liệu…'); setNotices([]);
    try {
      await request<void>(`/documents/${document.id}`, { method: 'DELETE' });
      setNotice(`Đã xóa ${document.filename}.`);
      await load();
    } catch (cause) {
      setNotice('');
      const message = errorText(cause);
      try { await load(); } catch { /* Giữ lỗi thao tác. */ }
      setError(`${message} Kiểm tra danh sách trước khi thử lại.`);
    } finally { busyRef.current = false; setBusy(false); }
  }

  function drop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault(); setDragging(false);
    if (busyRef.current || loading) return;
    if (event.dataTransfer.files.length !== 1) { setError('Vui lòng thêm từng tài liệu một.'); return; }
    void upload(event.dataTransfer.files[0]);
  }

  return <dialog ref={dialog} className="documents-dialog" aria-labelledby="documents-title"
    onCancel={(event) => { event.preventDefault(); if (!busyRef.current) onClose(); }}>
    <div className="documents-header"><h2 id="documents-title">Tài liệu</h2>
      <button className="icon-button" disabled={busy} onClick={onClose} aria-label="Đóng tài liệu"><X size={21} /></button></div>
    <div className={`dropzone ${dragging ? 'dragging' : ''} ${busy ? 'disabled' : ''}`}
      onDragOver={(event) => { event.preventDefault(); if (!busyRef.current && !loading) setDragging(true); }}
      onDragLeave={() => setDragging(false)} onDrop={drop}>
      <strong>Kéo tài liệu vào đây</strong><span>PDF, DOCX hoặc TXT · tối đa 20 MB mỗi tệp</span>
      <button className="secondary-button" disabled={busy || loading} onClick={() => input.current?.click()}>Chọn tài liệu</button>
      <input ref={input} type="file" accept=".pdf,.docx,.txt" hidden disabled={busy || loading} onChange={(event) => void upload(event.target.files?.[0])} />
    </div>
    {notice && <p className="document-notice" role="status">{busy && <LoaderCircle size={16} className="spin" />}{notice}</p>}
    {notices.map((item, index) => <p className="document-warning" key={index}>{item}</p>)}
    {error && <p className="error-banner" role="alert">{error}</p>}
    <div className="document-list-heading"><h3>Đã thêm ({documents.length})</h3><button className="text-button" disabled={busy || loading} onClick={() => void load().catch(() => undefined)}><RefreshCw size={14} />Tải lại</button></div>
    <div className="document-list" aria-busy={loading || busy}>
      {loading && !busy ? <p className="loading-state"><LoaderCircle size={18} className="spin" />Đang tải tài liệu…</p>
        : documents.length === 0 ? !busy && !error && <p className="documents-empty">Chưa có tài liệu nào.</p>
          : documents.map((document) => <div className="document-row" key={document.id}>
            <span className="document-icon"><FileText size={21} /></span><div><strong>{document.filename}</strong>
              <p>Đã thêm {new Date(document.added_at).toLocaleDateString('vi-VN')}</p></div>
            <button className="icon-button delete-document" disabled={busy || loading} onClick={() => void remove(document)} aria-label={`Xóa ${document.filename}`} title="Xóa tài liệu"><Trash2 size={17} /></button>
          </div>)}
    </div>
    <p className="documents-footnote">Chỉ thêm tài liệu bạn có quyền sử dụng, không chứa thông tin bệnh nhân. PDF dạng ảnh cần được chuyển thành văn bản trước.</p>
  </dialog>;
}
