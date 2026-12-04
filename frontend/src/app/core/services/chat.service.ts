import { Injectable } from '@angular/core';
import { catchError, Observable, throwError } from 'rxjs';
import { ApiService } from './api.service';
import { ChatResponse } from '../../models/chat.model';

@Injectable({
  providedIn: 'root'
})
export class ChatService {
  constructor(private apiService: ApiService) {}

  sendMessage(
    question: string,
    documentIds: string[],
    conversationId?: string,
    useDocuments = documentIds.length > 0
  ): Observable<ChatResponse> {
    const request = {
      question,
      document_ids: documentIds,
      use_documents: useDocuments,
      session_id: conversationId
    };

    return this.apiService.sendChat(request).pipe(
      catchError((error) => {
        const message = error.status === 401
          ? 'Sign in is required to use private documents and chat history.'
          : error.status === 503
            ? 'Private access is not configured. Contact your administrator.'
            : 'Unable to get a response from the document assistant.';
        return throwError(() => new Error(message));
      })
    );
  }
}
