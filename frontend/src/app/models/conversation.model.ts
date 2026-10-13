import { ChatMessage } from './chat.model';

export interface ConversationSummary {
  conversation_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationsResponse {
  conversations: ConversationSummary[];
}

export interface Conversation extends ConversationSummary {
  messages: ChatMessage[];
}
