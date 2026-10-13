import { CommonModule } from '@angular/common';
import { Component, DestroyRef, OnInit, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { DomSanitizer, SafeHtml } from '@angular/platform-browser';
import { marked } from 'marked';
import DOMPurify from 'dompurify';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { ChatService } from './core/services/chat.service';
import { DocumentService } from './core/services/document.service';
import { ApiService } from './core/services/api.service';
import { AuthService } from './core/services/auth.service';
import { ChatMessage } from './models/chat.model';
import { Document } from './models/document.model';
import { Conversation } from './models/conversation.model';

interface ChatSession {
  id: string;
  conversationId: string | null;
  title: string;
  messages: ChatMessage[];
  createdAt: Date;
  updatedAt: Date;
}

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './chat.component.html',
  styleUrl: './app.component.css'
})
export class ChatComponent implements OnInit {
  authLoading = true;
  authenticated = false;
  registering = false;
  authSubmitting = false;
  authEmail = '';
  authPassword = '';
  authError = '';
  documents: Document[] = [];
  selectedDocuments: string[] = [];
  sessions: ChatSession[] = [];
  activeSessionId: string | null = null;
  currentQuestion = '';
  loadingDocuments = false;
  sendingMessage = false;
  documentsError = '';
  chatError = '';
  deletingSessionId: string | null = null;
  private readonly destroyRef = inject(DestroyRef);

  constructor(
    private readonly documentService: DocumentService,
    private readonly chatService: ChatService,
    private readonly apiService: ApiService,
    private readonly authService: AuthService,
    private readonly sanitizer: DomSanitizer
  ) {}

  get activeSession(): ChatSession | undefined {
    return this.sessions.find((session) => session.id === this.activeSessionId);
  }

  get messages(): ChatMessage[] {
    return this.activeSession?.messages ?? [];
  }

  ngOnInit(): void {
    this.authService.sessionExpired$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe(() => {
        this.authenticated = false;
        this.authLoading = false;
        this.sessions = [];
        this.activeSessionId = null;
        this.authError = 'Your session expired. Sign in again to continue.';
      });

    this.authService.restoreSession().subscribe({
      next: () => this.openAuthenticatedApp(),
      error: (error: { status?: number }) => {
        this.authLoading = false;
        if (error.status !== 401) {
          this.authError = 'Sign-in is temporarily unavailable. Please try again.';
        }
      }
    });
  }

  submitAuthentication(): void {
    if (this.authSubmitting) {
      return;
    }

    this.authSubmitting = true;
    this.authError = '';
    const authenticate = this.registering
      ? this.authService.register(this.authEmail, this.authPassword)
      : this.authService.login(this.authEmail, this.authPassword);

    authenticate.subscribe({
      next: () => {
        this.authPassword = '';
        this.authSubmitting = false;
        this.openAuthenticatedApp();
      },
      error: (error: { status?: number }) => {
        this.authSubmitting = false;
        this.authError = error.status === 409
          ? 'An account with this email already exists. Sign in instead.'
          : error.status === 400 && this.registering
            ? 'Use a valid email and a password of at least 12 characters.'
            : error.status === 401
              ? 'Email or password is incorrect.'
              : 'Unable to sign in right now. Please try again.';
      }
    });
  }

  toggleAuthenticationMode(): void {
    this.registering = !this.registering;
    this.authPassword = '';
    this.authError = '';
  }

  private openAuthenticatedApp(): void {
    this.authenticated = true;
    this.authLoading = false;
    this.authError = '';
    this.loadDocuments();
    this.loadConversations();
  }

  renderMarkdown(content: string): SafeHtml {
    const parsed = marked.parse(content || '', { breaks: true, gfm: true });
    const html = typeof parsed === 'string' ? parsed : '';
    const sanitized = DOMPurify.sanitize(html, {
      USE_PROFILES: { html: true },
      ALLOWED_URI_REGEXP: /^(?:(?:https?|mailto|tel):|[^a-z]|[#/?])/i
    });
    return this.sanitizer.bypassSecurityTrustHtml(sanitized);
  }

  loadDocuments(): void {
    this.loadingDocuments = true;
    this.documentsError = '';

    this.documentService.loadDocuments().subscribe({
      next: (documents) => {
        this.documents = documents;
        this.selectedDocuments = documents.map((document) => document.document_id);
        this.documentsError = this.documentService.errorMessage;
      },
      error: () => {
        this.documentsError = this.documentService.errorMessage || 'Unable to load documents.';
      },
      complete: () => {
        this.loadingDocuments = false;
      }
    });
  }

  loadConversations(): void {
    this.apiService.getConversations().subscribe({
      next: (response) => {
        this.sessions = response.conversations.map((conversation) => ({
          id: conversation.conversation_id,
          conversationId: conversation.conversation_id,
          title: conversation.title,
          messages: [],
          createdAt: new Date(conversation.created_at),
          updatedAt: new Date(conversation.updated_at)
        }));
      },
      error: (error) => {
        this.chatError = error.status === 401
          ? 'Sign in is required to access private chat history.'
          : error.status === 503
            ? 'Private access is not configured. Contact your administrator.'
            : 'Unable to load chat history.';
      }
    });
  }

  createSession(title: string): ChatSession {
    const session: ChatSession = {
      id: crypto.randomUUID(),
      conversationId: null,
      title,
      messages: [],
      createdAt: new Date(),
      updatedAt: new Date()
    };

    this.sessions = [session, ...this.sessions];
    this.activeSessionId = session.id;
    return session;
  }

  selectSession(sessionId: string): void {
    this.activeSessionId = sessionId;
    this.chatError = '';
    const session = this.activeSession;
    if (!session?.conversationId || session.messages.length > 0) {
      return;
    }
    this.apiService.getConversation(session.conversationId).subscribe({
      next: (conversation) => this.applyConversation(session, conversation),
      error: () => {
        this.chatError = 'Unable to load this private conversation.';
      }
    });
  }

  private applyConversation(session: ChatSession, conversation: Conversation): void {
    session.title = conversation.title;
    session.messages = conversation.messages.map((message) => ({
      ...message,
      timestamp: message.timestamp ? new Date(message.timestamp) : undefined
    }));
  }

  deleteSession(event: Event, session: ChatSession): void {
    event.stopPropagation();
    if (this.deletingSessionId) {
      return;
    }
    if (!session.conversationId) {
      this.removeSession(session);
      return;
    }

    this.deletingSessionId = session.id;
    this.apiService.deleteConversation(session.conversationId).subscribe({
      next: () => {
        this.removeSession(session);
        this.deletingSessionId = null;
      },
      error: () => {
        this.chatError = 'Unable to delete this conversation. Please try again.';
        this.deletingSessionId = null;
      }
    });
  }

  private removeSession(session: ChatSession): void {
    this.sessions = this.sessions.filter((item) => item.id !== session.id);
    if (this.activeSessionId === session.id) {
      this.activeSessionId = null;
      this.createSession('New chat');
    }
  }

  newChat(): void {
    this.createSession('New chat');
    this.currentQuestion = '';
    this.chatError = '';
  }

  logout(): void {
    this.authService.logout().subscribe({
      next: () => this.clearAuthenticatedState(),
      error: () => {
        this.chatError = 'Unable to securely end the session. Please try again.';
      }
    });
  }

  private clearAuthenticatedState(): void {
    this.authenticated = false;
    this.sessions = [];
    this.activeSessionId = null;
    this.documents = [];
  }

  private getSessionForQuestion(): ChatSession {
    if (!this.activeSession) {
      return this.createSession('New chat');
    }
    return this.activeSession;
  }

  private buildHistoryTitle(question: string): string {
    const trimmed = question.trim();
    return trimmed.length > 40 ? `${trimmed.substring(0, 40)}...` : trimmed;
  }

  private sortSessionsByUpdatedAt(): void {
    this.sessions = [...this.sessions].sort(
      (first, second) => second.updatedAt.getTime() - first.updatedAt.getTime()
    );
  }

  submitQuestion(): void {
    if (this.sendingMessage) {
      return;
    }

    if (!this.currentQuestion.trim()) {
      this.chatError = 'Enter a question.';
      return;
    }

    const question = this.currentQuestion.trim();
    const session = this.getSessionForQuestion();
    const documentIds = this.selectedDocuments.length > 0
      ? [...this.selectedDocuments]
      : this.documents.map((document) => document.document_id);

    if (documentIds.length === 0) {
      this.chatError = 'Unable to load documents.';
      return;
    }

    const userMessage: ChatMessage = {
      role: 'user',
      content: question,
      timestamp: new Date()
    };

    session.messages = [...session.messages, userMessage];
    session.title = session.title === 'New chat' ? this.buildHistoryTitle(question) : session.title;
    session.updatedAt = new Date();
    this.sortSessionsByUpdatedAt();
    this.currentQuestion = '';
    this.chatError = '';
    this.sendingMessage = true;

    this.chatService.sendMessage(question, documentIds, session.conversationId ?? undefined).subscribe({
      next: (response) => {
        session.conversationId = response.conversation_id ?? session.conversationId;
        const assistantMessage: ChatMessage = {
          role: 'assistant',
          content: response.answer ?? '',
          sources: response.sources ?? [],
          timestamp: new Date()
        };

        session.messages = [...session.messages, assistantMessage];
        session.updatedAt = new Date();
        this.sortSessionsByUpdatedAt();
        this.sendingMessage = false;
      },
      error: (error: unknown) => {
        this.sendingMessage = false;
        this.chatError = error instanceof Error
          ? error.message
          : 'Unable to get a response from the document assistant.';
      }
    });
  }
}
