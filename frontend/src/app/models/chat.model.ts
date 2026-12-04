import { Source } from './source.model';

export interface ChatRequest {
  question: string;
  document_ids: string[];
  use_documents?: boolean;
  session_id?: string;
  conversation_id?: string;
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  session_id?: string;
  conversation_id?: string;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  timestamp?: Date | string;
}
