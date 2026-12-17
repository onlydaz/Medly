import type { ChatEvent } from './types';

export function errorText(error: unknown): string {
  if (error instanceof SyntaxError || error instanceof TypeError || error instanceof DOMException) {
    return 'Không nhận được phản hồi đầy đủ. Vui lòng thử lại.';
  }
  return error instanceof Error ? error.message : 'Có lỗi xảy ra. Vui lòng thử lại.';
}

function responseError(status: number, detail?: unknown): Error {
  // Chỉ dùng chi tiết lỗi để chọn thông báo; không đưa lỗi kỹ thuật lên giao diện.
  if (typeof detail === 'string') {
    if (detail.includes('mật khẩu')) return new Error('Tài liệu được bảo vệ bằng mật khẩu. Vui lòng chọn bản có thể đọc.');
    if (detail.includes('không có text') || detail.includes('Không tạo được chunk')) {
      return new Error('Không tìm thấy văn bản trong tài liệu. Với bản quét, hãy chuyển ảnh thành văn bản trước.');
    }
    if (detail.includes('UTF-8')) return new Error('Không đọc được tệp TXT. Vui lòng lưu lại tệp với mã hóa UTF-8.');
    if (detail.includes('ngân sách prompt')) return new Error('Nội dung tham khảo quá dài để xử lý. Vui lòng thử một câu hỏi khác.');
  }
  const messages: Record<number, string> = {
    403: 'Yêu cầu chưa được chấp nhận. Vui lòng tải lại trang.',
    404: 'Không tìm thấy nội dung này. Vui lòng tải lại.',
    413: 'Tài liệu hoặc nội dung gửi lên quá lớn. Vui lòng kiểm tra lại.',
    415: 'Không đọc được định dạng tài liệu. Vui lòng chọn PDF, DOCX hoặc TXT.',
    422: 'Chưa đọc được nội dung gửi lên. Vui lòng kiểm tra tài liệu hoặc câu hỏi.',
    503: 'Dịch vụ đang bận hoặc chưa sẵn sàng. Vui lòng thử lại.',
  };
  return new Error(messages[status] ?? 'Chưa thể hoàn tất yêu cầu. Vui lòng thử lại.');
}

export async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  let response: Response;
  const signal = options.signal ?? AbortSignal.timeout((options.method ?? 'GET') === 'GET' ? 15000 : 300000);
  try {
    response = await fetch(`/api${path}`, { ...options, signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    if (signal?.aborted) throw new Error('Phản hồi lâu hơn dự kiến. Vui lòng thử lại sau.');
    throw new Error('Không thể kết nối. Vui lòng thử lại sau.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw responseError(response.status, body?.detail);
  }
  if (response.status === 204) return undefined as T;
  const contentType = response.headers.get('content-type') ?? '';
  if (!contentType.includes('application/json')) {
    throw new Error('Không đọc được phản hồi. Vui lòng tải lại trang.');
  }
  return response.json() as Promise<T>;
}

export async function streamChat(
  question: string, conversationId: number | null, signal: AbortSignal,
  onEvent: (event: ChatEvent) => void,
): Promise<void> {
  const controller = new AbortController();
  let timeoutDetail = '';
  let idleTimer: ReturnType<typeof setTimeout> | undefined;
  const forwardAbort = () => controller.abort();
  const resetIdle = () => {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      timeoutDetail = 'Phản hồi lâu hơn dự kiến. Bạn có thể tải lại cuộc trò chuyện hoặc thử lại sau.';
      controller.abort();
    }, 90000);
  };
  const totalTimer = setTimeout(() => {
    timeoutDetail = 'Chưa thể hoàn tất câu trả lời. Vui lòng tải lại cuộc trò chuyện trước khi thử lại.';
    controller.abort();
  }, 240000);
  signal.addEventListener('abort', forwardAbort, { once: true });
  if (signal.aborted) forwardAbort();
  resetIdle();
  try {
    let response: Response;
    try {
      response = await fetch('/api/chat', {
        method: 'POST', signal: controller.signal,
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify({ question, conversation_id: conversationId, stream: true }),
      });
    } catch (error) {
      if (controller.signal.aborted) throw error;
      throw new Error('Không thể gửi câu hỏi. Vui lòng kiểm tra kết nối và thử lại.');
    }
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw responseError(response.status, body?.detail);
    }
    if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
      throw new Error('Chưa nhận được câu trả lời. Vui lòng thử lại.');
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
            throw new Error('Không đọc được câu trả lời. Vui lòng thử lại.');
          }
          onEvent(event.type === 'error' ? { ...event, detail: responseError(503, event.detail).message } : event);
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
        resetIdle();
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
      if (!ended) throw new Error('Kết nối bị ngắt khi đang trả lời. Vui lòng tải lại cuộc trò chuyện.');
    } finally {
      await reader.cancel().catch(() => undefined);
      reader.releaseLock();
    }
  } catch (error) {
    if (timeoutDetail) throw new Error(timeoutDetail);
    throw error;
  } finally {
    clearTimeout(idleTimer);
    clearTimeout(totalTimer);
    signal.removeEventListener('abort', forwardAbort);
  }
}
