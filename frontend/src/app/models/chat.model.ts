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
  citations?: Source[];
  session_id?: string;
  conversation_id?: string;
  graph_trace?: {
    nodes?: string[];
    rewrite_count?: number;
    retrieved_count?: number;
    graded_count?: number;
    relevant_count?: number;
    standalone_query?: string;
    grounding_ok?: boolean;
    thread_id?: string;
  };
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  timestamp?: Date | string;
}
