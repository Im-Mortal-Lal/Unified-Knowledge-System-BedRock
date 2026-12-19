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
  graph_trace?: GraphTrace;
}

export interface GraphTrace {
  nodes?: string[];
  rewrite_count?: number;
  retrieved_count?: number;
  reranked_count?: number;
  graded_count?: number;
  relevant_count?: number;
  standalone_query?: string;
  grounding_ok?: boolean;
  thread_id?: string;
  retrieval_mode?: string;
  rerank_backend?: string;
  query_rewrite_backend?: string;
  timings_ms?: Record<string, number>;
  stage_timings?: { node: string; ms: number }[];
  total_latency_ms?: number;
  hop_count?: number;
  sub_queries?: string[];
  pages_covered?: number[];
  missing_aspects?: string[];
  toc_hits?: { heading?: string; page_start?: number; page_end?: number }[];
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  graphTrace?: GraphTrace;
  graph_trace?: GraphTrace;
  timestamp?: Date | string;
}
