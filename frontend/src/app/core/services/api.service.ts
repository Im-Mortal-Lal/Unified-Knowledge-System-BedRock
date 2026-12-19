import { Injectable } from '@angular/core';
import { HttpClient, HttpEvent } from '@angular/common/http';
import { Observable } from 'rxjs';
import { environment } from '../../../environments/environment';
import { ChatRequest, ChatResponse } from '../../models/chat.model';
import { Document, DocumentsResponse } from '../../models/document.model';
import {
  Conversation,
  ConversationsResponse,
  CreateConversationResponse
} from '../../models/conversation.model';

export interface DocumentUploadResponse {
  status: string;
  data: Document;
}

@Injectable({
  providedIn: 'root'
})
export class ApiService {
  constructor(private http: HttpClient) {}

  getDocuments(): Observable<DocumentsResponse> {
    return this.http.get<DocumentsResponse>(`${environment.apiUrl}/documents`, { withCredentials: true });
  }

  uploadDocument(file: File): Observable<DocumentUploadResponse> {
    return this.http.post<DocumentUploadResponse>(
      `${environment.apiUrl}/documents`,
      this.documentForm(file),
      { withCredentials: true }
    );
  }

  uploadDocumentWithProgress(file: File): Observable<HttpEvent<DocumentUploadResponse>> {
    return this.http.post<DocumentUploadResponse>(
      `${environment.apiUrl}/documents`,
      this.documentForm(file),
      { withCredentials: true, reportProgress: true, observe: 'events' }
    );
  }

  deleteDocument(documentId: string): Observable<{ status: string; document_id: string }> {
    return this.http.delete<{ status: string; document_id: string }>(
      `${environment.apiUrl}/documents/${encodeURIComponent(documentId)}`,
      { withCredentials: true }
    );
  }

  private documentForm(file: File): FormData {
    const formData = new FormData();
    formData.append('file', file);
    return formData;
  }

  sendChat(request: ChatRequest): Observable<ChatResponse> {
    return this.http.post<ChatResponse>(`${environment.apiUrl}/chat`, request, { withCredentials: true });
  }

  getConversations(): Observable<ConversationsResponse> {
    return this.http.get<ConversationsResponse>(`${environment.apiUrl}/conversations`, { withCredentials: true });
  }

  createConversation(): Observable<CreateConversationResponse> {
    return this.http.post<CreateConversationResponse>(
      `${environment.apiUrl}/conversations`,
      {},
      { withCredentials: true }
    );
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

  renameConversation(conversationId: string, title: string): Observable<{ session_id: string; title: string }> {
    return this.http.patch<{ session_id: string; title: string }>(
      `${environment.apiUrl}/conversations/${encodeURIComponent(conversationId)}`,
      { title },
      { withCredentials: true }
    );
  }
}
