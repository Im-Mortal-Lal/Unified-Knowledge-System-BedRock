import { Source } from './source.model';

export interface ChatRequest {
  question: string;
  document_ids: string[];
  conversation_id?: string;
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  conversation_id?: string;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  timestamp?: Date | string;
}
