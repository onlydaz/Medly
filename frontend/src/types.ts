export interface Source {
  citation_id?: number | null;
  id: number;
  document_id: number;
  filename: string;
  page: number | null;
  text: string;
}

export interface Health {
  status: 'ok' | 'degraded';
  backend: 'ok';
  llm_model: string;
  embedding_ready: boolean;
  index_ready: boolean;
  ollama_ready: boolean;
  model_available: boolean;
}

export interface ConversationSummary {
  id: number;
  title: string;
  created_at: string;
  message_count: number;
}

export interface Message {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
  sources: Source[];
}

export interface Conversation {
  id: number;
  title: string;
  created_at: string;
  messages: Message[];
}

export interface DocumentRecord {
  id: number;
  filename: string;
  added_at: string;
  chunk_count: number;
}

export interface UploadResult {
  document: DocumentRecord;
  duplicate: boolean;
  notices: string[];
}

export interface ChatResult {
  conversation_id: number;
  answer: string;
  sources: Source[];
  truncated: boolean;
  saved: boolean;
}

export type ChatEvent =
  | { type: 'metadata'; conversation_id: number }
  | { type: 'sources'; sources: Source[] }
  | { type: 'token'; delta: string }
  | { type: 'done'; result: ChatResult }
  | { type: 'error'; conversation_id?: number | null; detail: string };

// Chỉ nằm trong bộ nhớ UI; không được coi là lịch sử SQLite đã lưu.
export interface PendingTurn {
  question: string;
  answer: string;
  sources: Source[];
  status: 'streaming' | 'stopped' | 'error' | 'unsaved' | 'syncing' | 'sync-error';
  phase?: 'retrieving' | 'generating';
  detail?: string;
}
