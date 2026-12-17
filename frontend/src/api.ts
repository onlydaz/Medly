import type { ChatEvent } from './types';

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : 'Đã xảy ra lỗi. Vui lòng thử lại.';
}

export async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  let response: Response;
  const signal = options.signal ?? ((options.method ?? 'GET') === 'GET' ? AbortSignal.timeout(15000) : undefined);
  try {
    response = await fetch(`/api${path}`, { ...options, signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    if (signal?.aborted) throw new Error('Backend chưa phản hồi kịp thời. Máy có thể đang bận; hãy thử tải lại.');
    throw new Error('Không kết nối được backend. Kiểm tra FastAPI đang chạy trên cổng 8000.');
  }
  if (!response.ok) {
    let detail = `Yêu cầu thất bại (HTTP ${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === 'string') detail = body.detail;
      else if (Array.isArray(body.detail)) {
        detail = body.detail.map((item: { msg?: string }) => item.msg ?? 'Dữ liệu không hợp lệ.').join(' ');
      }
    } catch { /* Proxy/backend có thể trả HTML hoặc body rỗng khi offline. */ }
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  const contentType = response.headers.get('content-type') ?? '';
  if (!contentType.includes('application/json')) {
    throw new Error('Backend không trả JSON hợp lệ. Kiểm tra kết nối và Vite proxy.');
  }
  return response.json() as Promise<T>;
}

export async function streamChat(
  question: string, conversationId: number | null, signal: AbortSignal,
  onEvent: (event: ChatEvent) => void,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch('/api/chat', {
      method: 'POST', signal,
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ question, conversation_id: conversationId, stream: true }),
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error('Không kết nối được backend để gửi câu hỏi. Kiểm tra FastAPI và Vite proxy.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Không gửi được câu hỏi (HTTP ${response.status}).`);
  }
  if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
    throw new Error('Backend không trả SSE stream hợp lệ.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let ended = false;
  // Tách theo dòng, giữ nguyên dòng/event còn dở giữa các network chunk và UTF-8 byte.
  let eventName = 'message';
  let dataLines: string[] = [];
  function consumeLine(line: string) {
    if (line === '') {
      if (dataLines.length) {
        const event = JSON.parse(dataLines.join('\n')) as ChatEvent;
        if (event.type !== eventName || !['metadata', 'sources', 'token', 'done', 'error'].includes(event.type)) {
          throw new Error('Event SSE không khớp API contract.');
        }
        onEvent(event);
        ended = event.type === 'done' || event.type === 'error';
      }
      eventName = 'message';
      dataLines = [];
    } else if (!line.startsWith(':')) {
      const colon = line.indexOf(':');
      const field = colon < 0 ? line : line.slice(0, colon);
      const value = colon < 0 ? '' : line.slice(colon + 1).replace(/^ /, '');
      if (field === 'event') eventName = value;
      if (field === 'data') dataLines.push(value);
    }
  }
  try {
    while (!ended) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let newline: number;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline).replace(/\r$/, '');
        buffer = buffer.slice(newline + 1);
        consumeLine(line);
        if (ended) break;
      }
      if (done) break;
    }
    if (!ended) throw new Error('Kết nối bị ngắt trước khi có kết quả hoàn tất. Câu trả lời chưa được xác nhận đã lưu.');
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
