import { CommonModule } from '@angular/common';
import { HttpEventType } from '@angular/common/http';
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
import { ChatMessage, GraphTrace } from './models/chat.model';
import { Document, DocumentSection } from './models/document.model';
import { Source } from './models/source.model';
import { Conversation } from './models/conversation.model';

interface SourcePageGroup {
  page: number | string | null;
  sources: Source[];
}

interface SourceDocumentGroup {
  documentId: string;
  filename: string;
  pages: SourcePageGroup[];
}

interface ChatSession {
  id: string;
  conversationId: string | null;
  title: string;
  messages: ChatMessage[];
  createdAt: Date;
  updatedAt: Date;
  loaded: boolean;
  loading: boolean;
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
  useUploadedDocuments = false;
  sessions: ChatSession[] = [];
  activeSessionId: string | null = null;
  currentQuestion = '';
  loadingDocuments = false;
  uploadingDocument = false;
  loadingConversations = false;
  sendingMessage = false;
  creatingSession = false;
  documentsError = '';
  documentUploadError = '';
  documentUploadSuccess = '';
  uploadProgress: number | null = null;
  dragging = false;
  deletingDocumentId: string | null = null;
  chatError = '';
  historyError = '';
  deletingSessionId: string | null = null;
  theme: 'light' | 'dark' = 'light';
  expandedDocuments = new Set<string>();
  highlightedCitation: string | null = null;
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
    this.applyTheme(localStorage.getItem('document-ai-theme') === 'dark' ? 'dark' : 'light');
    this.authService.sessionExpired$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe(() => {
        this.authenticated = false;
        this.authLoading = false;
        this.sessions = [];
        this.activeSessionId = null;
        localStorage.removeItem('active-chat-session');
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
    const withPageRefs = sanitized.replace(
      /\[Page (\d+)\]/g,
      '<button type="button" class="page-ref" data-page="$1">p. $1</button>'
    );
    return this.sanitizer.bypassSecurityTrustHtml(withPageRefs);
  }

  toggleTheme(): void {
    this.applyTheme(this.theme === 'dark' ? 'light' : 'dark');
  }

  private applyTheme(theme: 'light' | 'dark'): void {
    this.theme = theme;
    document.documentElement.dataset['theme'] = theme;
    localStorage.setItem('document-ai-theme', theme);
  }

  toggleSections(documentId: string): void {
    const next = new Set(this.expandedDocuments);
    if (next.has(documentId)) {
      next.delete(documentId);
    } else {
      next.add(documentId);
    }
    this.expandedDocuments = next;
  }

  sectionsOpen(documentId: string): boolean {
    return this.expandedDocuments.has(documentId);
  }

  pageRange(section: DocumentSection): string {
    const start = section.page_start;
    const end = section.page_end ?? start;
    if (start == null) {
      return 'pages unknown';
    }
    if (end == null || end === start) {
      return `p. ${start}`;
    }
    return `p. ${start}–${end}`;
  }

  groupedSources(message: ChatMessage): SourceDocumentGroup[] {
    const groups: SourceDocumentGroup[] = [];
    for (const source of message.sources ?? []) {
      const documentId = source.document_id || source.filename || 'document';
      let documentGroup = groups.find((group) => group.documentId === documentId);
      if (!documentGroup) {
        documentGroup = {
          documentId,
          filename: source.filename || source.document_id || 'Document',
          pages: []
        };
        groups.push(documentGroup);
      }
      const page = source.page ?? null;
      let pageGroup = documentGroup.pages.find((group) => group.page === page);
      if (!pageGroup) {
        pageGroup = { page, sources: [] };
        documentGroup.pages.push(pageGroup);
      }
      pageGroup.sources.push(source);
    }
    return groups;
  }

  pageBadge(page: number | string | null | undefined): string {
    return page === null || page === undefined || page === '' ? 'p. ?' : `p. ${page}`;
  }

  citationId(messageIndex: number, source: Source): string {
    return `cite-${messageIndex}-${source.document_id || 'doc'}-${source.page ?? 'x'}-${source.chunk_id || 'chunk'}`;
  }

  activateCitation(messageIndex: number, message: ChatMessage, page: number | string | null | undefined): void {
    const sources = message.sources ?? [];
    const source = sources.find((item) => String(item.page ?? '') === String(page ?? ''));
    if (!source) {
      return;
    }
    const id = this.citationId(messageIndex, source);
    this.highlightedCitation = id;
    const card = document.getElementById(id);
    card?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    if (card instanceof HTMLDetailsElement) {
      card.open = true;
    }
  }

  onAssistantClick(event: MouseEvent, message: ChatMessage, messageIndex: number): void {
    const target = event.target as HTMLElement | null;
    const button = target?.closest?.('.page-ref') as HTMLElement | null;
    const page = button?.dataset?.['page'];
    if (!page) {
      return;
    }
    event.preventDefault();
    this.activateCitation(messageIndex, message, page);
  }

  loadDocuments(): void {
    this.loadingDocuments = true;
    this.documentsError = '';

    this.documentService.loadDocuments().subscribe({
      next: (documents) => {
        this.documents = documents;
        this.selectedDocuments = documents.map((document) => document.document_id);
        this.useUploadedDocuments = documents.length > 0;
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

  onDocumentSelectionChange(documentId: string, event: Event): void {
    const checked = (event.target as HTMLInputElement).checked;
    if (checked) {
      if (!this.selectedDocuments.includes(documentId)) {
        this.selectedDocuments = [...this.selectedDocuments, documentId];
      }
      return;
    }
    this.selectedDocuments = this.selectedDocuments.filter((id) => id !== documentId);
  }

  uploadDocument(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (file) {
      this.beginUpload(file);
    }
  }

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.dragging = true;
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    this.dragging = false;
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    this.dragging = false;
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      this.beginUpload(file);
    }
  }

  refreshDocuments(): void {
    this.loadDocuments();
  }

  deleteDocument(documentId: string): void {
    this.deletingDocumentId = documentId;
    this.documentUploadError = '';
    this.apiService.deleteDocument(documentId).subscribe({
      next: () => {
        this.selectedDocuments = this.selectedDocuments.filter((id) => id !== documentId);
        this.deletingDocumentId = null;
        this.documentUploadSuccess = 'Document removed.';
        this.loadDocuments();
      },
      error: () => {
        this.deletingDocumentId = null;
        this.documentUploadError = 'Unable to delete that document.';
      }
    });
  }

  formatBytes(value?: number | null): string {
    if (!value) {
      return '';
    }
    if (value < 1024) {
      return `${value} B`;
    }
    if (value < 1024 * 1024) {
      return `${(value / 1024).toFixed(1)} KB`;
    }
    return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  }

  nodeTiming(trace: GraphTrace | undefined, node: string): number | null {
    const value = trace?.timings_ms?.[node];
    return typeof value === 'number' ? value : null;
  }

  private beginUpload(file: File): void {
    this.documentUploadError = '';
    this.documentUploadSuccess = '';
    const extension = file.name.toLowerCase().split('.').pop();
    const validPdf = extension === 'pdf' && (file.type === 'application/pdf' || file.type === '');
    const validCsv = extension === 'csv' && [
      'text/csv',
      'application/csv',
      'application/vnd.ms-excel',
      'text/plain',
      'application/octet-stream',
      ''
    ].includes(file.type);
    if (!validPdf && !validCsv) {
      this.documentUploadError = 'Choose a PDF or CSV file to upload.';
      return;
    }

    this.uploadingDocument = true;
    this.uploadProgress = 0;
    this.apiService.uploadDocumentWithProgress(file).subscribe({
      next: (event) => {
        if (event.type === HttpEventType.UploadProgress && event.total) {
          this.uploadProgress = Math.round((100 * event.loaded) / event.total);
        }
        if (event.type === HttpEventType.Response && event.body) {
          this.documentUploadSuccess = `${event.body.data.filename} uploaded successfully.`;
          this.uploadProgress = 100;
          this.loadDocuments();
        }
      },
      error: (error: { status?: number }) => {
        this.documentUploadError = error.status === 413
          ? 'This file exceeds the maximum allowed upload size.'
          : error.status === 400
            ? 'The file could not be accepted. Choose a valid PDF or UTF-8 CSV.'
            : error.status === 503
              ? 'Document processing is temporarily unavailable.'
              : 'Unable to upload this file. Please try again.';
        this.uploadingDocument = false;
        this.uploadProgress = null;
      },
      complete: () => {
        this.uploadingDocument = false;
        this.uploadProgress = null;
      }
    });
  }

  loadConversations(): void {
    this.loadingConversations = true;
    this.historyError = '';
    this.apiService.getConversations().subscribe({
      next: (response) => {
        this.loadingConversations = false;
        this.sessions = response.conversations.map((conversation) => ({
          id: conversation.session_id,
          conversationId: conversation.session_id,
          title: conversation.title,
          messages: [],
          createdAt: new Date(conversation.created_at),
          updatedAt: new Date(conversation.updated_at),
          loaded: false,
          loading: false
        }));
        const savedSessionId = localStorage.getItem('active-chat-session');
        if (savedSessionId && this.sessions.some((session) => session.id === savedSessionId)) {
          this.selectSession(savedSessionId);
        } else {
          localStorage.removeItem('active-chat-session');
          this.activeSessionId = null;
        }
      },
      error: (error) => {
        this.loadingConversations = false;
        this.historyError = error.status === 401
          ? 'Sign in is required to access private chat history.'
          : error.status === 503
            ? 'Private access is not configured. Contact your administrator.'
            : 'Unable to load chat history.';
      }
    });
  }

  private createSession(afterCreated?: () => void): void {
    if (this.creatingSession) {
      return;
    }
    this.creatingSession = true;
    this.chatError = '';
    this.apiService.createConversation().subscribe({
      next: (response) => {
        const session: ChatSession = {
          id: response.session_id,
          conversationId: response.session_id,
          title: response.title,
          messages: [],
          createdAt: new Date(response.created_at),
          updatedAt: new Date(response.updated_at),
          loaded: true,
          loading: false
        };
        this.sessions = [session, ...this.sessions.filter((item) => item.id !== session.id)];
        this.activeSessionId = session.id;
        localStorage.setItem('active-chat-session', session.id);
        this.creatingSession = false;
        afterCreated?.();
      },
      error: () => {
        this.creatingSession = false;
        this.chatError = 'Unable to create a new conversation. Please try again.';
      }
    });
  }

  selectSession(sessionId: string): void {
    this.activeSessionId = sessionId;
    localStorage.setItem('active-chat-session', sessionId);
    this.chatError = '';
    const session = this.activeSession;
    if (!session?.conversationId || session.loaded || session.loading) {
      return;
    }
    session.loading = true;
    this.apiService.getConversation(session.conversationId).subscribe({
      next: (conversation) => {
        session.loading = false;
        this.applyConversation(session, conversation);
      },
      error: () => {
        session.loading = false;
        if (this.activeSessionId === sessionId) {
          this.chatError = 'Unable to load this private conversation.';
        }
      }
    });
  }

  private applyConversation(session: ChatSession, conversation: Conversation): void {
    session.title = conversation.title;
    session.messages = conversation.messages.map((message) => ({
      ...message,
      graphTrace: message.graphTrace ?? message.graph_trace,
      timestamp: message.timestamp ? new Date(message.timestamp) : undefined
    }));
    session.loaded = true;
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
      localStorage.removeItem('active-chat-session');
      if (this.sessions.length > 0) {
        this.selectSession(this.sessions[0].id);
      }
    }
  }

  newChat(): void {
    this.currentQuestion = '';
    this.chatError = '';
    this.createSession();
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
    localStorage.removeItem('active-chat-session');
  }

  private buildHistoryTitle(question: string): string {
    const trimmed = question.trim();
    if (trimmed.length <= 80) {
      return trimmed;
    }
    return `${trimmed.slice(0, 77).trimEnd()}...`;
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
    const documentIds = this.useUploadedDocuments
      ? [...this.selectedDocuments]
      : [];

    if (this.useUploadedDocuments && documentIds.length === 0) {
      this.chatError =
        'Select at least one document, or turn off document context to ask a general question.';
      return;
    }

    if (!this.activeSession) {
      this.createSession(() => this.submitQuestion());
      return;
    }
    if (this.activeSession.loading) {
      this.chatError = 'Wait for this conversation to finish loading.';
      return;
    }

    const userMessage: ChatMessage = {
      role: 'user',
      content: question,
      timestamp: new Date()
    };

    const session = this.activeSession;
    if (!session) {
      return;
    }
    const previousUpdatedAt = session.updatedAt;
    const wasNewSession = session.title.toLowerCase() === 'new chat';
    session.messages = [...session.messages, userMessage];
    if (wasNewSession) {
      session.title = this.buildHistoryTitle(question);
    }
    session.updatedAt = new Date();
    this.sortSessionsByUpdatedAt();
    this.currentQuestion = '';
    this.chatError = '';
    this.sendingMessage = true;

    this.chatService.sendMessage(
      question,
      documentIds,
      session.conversationId ?? undefined,
      this.useUploadedDocuments
    ).subscribe({
      next: (response) => {
        session.conversationId = response.session_id
          ?? response.conversation_id
          ?? session.conversationId;
        const assistantMessage: ChatMessage = {
          role: 'assistant',
          content: response.answer ?? '',
          sources: response.sources ?? [],
          graphTrace: response.graph_trace,
          timestamp: new Date()
        };

        session.messages = [...session.messages, assistantMessage];
        session.updatedAt = new Date();
        this.sortSessionsByUpdatedAt();
        this.sendingMessage = false;
      },
      error: (error: unknown) => {
        session.messages = session.messages.filter((message) => message !== userMessage);
        session.updatedAt = previousUpdatedAt;
        if (wasNewSession) {
          session.title = 'New Chat';
        }
        this.currentQuestion = question;
        this.sendingMessage = false;
        this.chatError = error instanceof Error
          ? error.message
          : 'Unable to get a response from the document assistant.';
      }
    });
  }
}
