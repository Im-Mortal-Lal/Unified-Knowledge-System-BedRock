import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { environment } from '../../../environments/environment';
import { ChatRequest, ChatResponse } from '../../models/chat.model';
import { DocumentsResponse } from '../../models/document.model';
import { Conversation, ConversationsResponse } from '../../models/conversation.model';

@Injectable({
  providedIn: 'root'
})
export class ApiService {
  constructor(private http: HttpClient) {}

  getDocuments(): Observable<DocumentsResponse> {
    return this.http.get<DocumentsResponse>(`${environment.apiUrl}/documents`, { withCredentials: true });
  }

  sendChat(request: ChatRequest): Observable<ChatResponse> {
    return this.http.post<ChatResponse>(`${environment.apiUrl}/chat`, request, { withCredentials: true });
  }

  getConversations(): Observable<ConversationsResponse> {
    return this.http.get<ConversationsResponse>(`${environment.apiUrl}/conversations`, { withCredentials: true });
  }

  getConversation(conversationId: string): Observable<Conversation> {
    return this.http.get<Conversation>(
      `${environment.apiUrl}/conversations/${encodeURIComponent(conversationId)}`,
      { withCredentials: true }
    );
  }

  deleteConversation(conversationId: string): Observable<{ status: string; message: string }> {
    return this.http.delete<{ status: string; message: string }>(
      `${environment.apiUrl}/conversations/${encodeURIComponent(conversationId)}`,
      { withCredentials: true }
    );
  }
}
