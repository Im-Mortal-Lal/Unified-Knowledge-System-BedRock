import { TestBed } from '@angular/core/testing';
import { EMPTY, of } from 'rxjs';
import { ApiService } from './core/services/api.service';
import { AuthService } from './core/services/auth.service';
import { ChatService } from './core/services/chat.service';
import { DocumentService } from './core/services/document.service';
import { ChatComponent } from './chat.component';

const sessionId = '650000000000000000000001';
const createdAt = '2026-01-01T00:00:00Z';

describe('ChatComponent conversations', () => {
  let api: jasmine.SpyObj<ApiService>;
  let chat: jasmine.SpyObj<ChatService>;
  let documents: jasmine.SpyObj<DocumentService>;

  beforeEach(async () => {
    localStorage.removeItem('active-chat-session');
    api = jasmine.createSpyObj<ApiService>(
      'ApiService',
      ['getConversations', 'createConversation', 'getConversation', 'deleteConversation']
    );
    api.getConversations.and.returnValue(of({ conversations: [] }));
    api.createConversation.and.returnValue(of({
      session_id: sessionId,
      conversation_id: sessionId,
      title: 'New Chat',
      created_at: createdAt,
      updated_at: createdAt
    }));
    api.getConversation.and.returnValue(of({
      session_id: sessionId,
      conversation_id: sessionId,
      title: 'Saved conversation',
      created_at: createdAt,
      updated_at: createdAt,
      messages: [{ role: 'user', content: 'Saved question' }]
    }));
    api.deleteConversation.and.returnValue(of({ status: 'success', message: 'Conversation deleted' }));
    chat = jasmine.createSpyObj<ChatService>('ChatService', ['sendMessage']);
    chat.sendMessage.and.returnValue(of({
      answer: 'A grounded answer.',
      sources: [],
      session_id: sessionId,
      conversation_id: sessionId
    }));
    documents = jasmine.createSpyObj<DocumentService>('DocumentService', ['loadDocuments']);
    documents.errorMessage = '';
    documents.loadDocuments.and.returnValue(of([]));

    await TestBed.configureTestingModule({
      imports: [ChatComponent],
      providers: [
        { provide: ApiService, useValue: api },
        { provide: ChatService, useValue: chat },
        { provide: DocumentService, useValue: documents },
        {
          provide: AuthService,
          useValue: {
            restoreSession: () => of({ user_id: 'user-1' }),
            sessionExpired$: EMPTY,
            logout: () => of(undefined)
          }
        }
      ]
    }).compileComponents();
  });

  afterEach(() => {
    localStorage.removeItem('active-chat-session');
  });

  it('creates a persistent backend session and sends messages with that session id', () => {
    const fixture = TestBed.createComponent(ChatComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.newChat();
    expect(api.createConversation).toHaveBeenCalled();
    expect(component.activeSessionId).toBe(sessionId);
    expect(localStorage.getItem('active-chat-session')).toBe(sessionId);

    component.currentQuestion = 'What does the policy say?';
    component.submitQuestion();
    expect(chat.sendMessage).toHaveBeenCalledWith(
      'What does the policy say?',
      [],
      sessionId,
      false
    );
    expect(component.messages[1].content).toBe('A grounded answer.');
    fixture.destroy();
  });

  it('restores the saved session and loads its persisted messages after reload', () => {
    localStorage.setItem('active-chat-session', sessionId);
    api.getConversations.and.returnValue(of({
      conversations: [{
        session_id: sessionId,
        conversation_id: sessionId,
        title: 'Saved conversation',
        created_at: createdAt,
        updated_at: createdAt
      }]
    }));
    const fixture = TestBed.createComponent(ChatComponent);
    fixture.detectChanges();

    expect(api.getConversation).toHaveBeenCalledWith(sessionId);
    expect(fixture.componentInstance.activeSessionId).toBe(sessionId);
    expect(fixture.componentInstance.messages[0].content).toBe('Saved question');
    fixture.destroy();
  });

  it('enables document context by default when authorized employee files are available', () => {
    documents.loadDocuments.and.returnValue(of([{
      document_id: 'employee-csv',
      filename: 'employees.csv',
      file_type: 'csv'
    }]));
    const fixture = TestBed.createComponent(ChatComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    expect(component.useUploadedDocuments).toBeTrue();
    expect(component.selectedDocuments).toEqual(['employee-csv']);
    component.newChat();
    component.currentQuestion = 'Tell total no. of employees present in the company';
    component.submitQuestion();

    expect(chat.sendMessage).toHaveBeenCalledWith(
      'Tell total no. of employees present in the company',
      ['employee-csv'],
      sessionId,
      true
    );
    fixture.destroy();
  });

  it('does not silently select all files when document context has no selection', () => {
    documents.loadDocuments.and.returnValue(of([{
      document_id: 'employee-csv',
      filename: 'employees.csv',
      file_type: 'csv'
    }]));
    const fixture = TestBed.createComponent(ChatComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;
    component.selectedDocuments = [];
    component.currentQuestion = 'How many employees are present?';

    component.submitQuestion();

    expect(chat.sendMessage).not.toHaveBeenCalled();
    expect(component.chatError).toContain('Select at least one document');
    fixture.destroy();
  });

  it('restores the LangGraph trace when a saved chat is reopened', () => {
    localStorage.setItem('active-chat-session', sessionId);
    api.getConversations.and.returnValue(of({
      conversations: [{
        session_id: sessionId,
        conversation_id: sessionId,
        title: 'Saved conversation',
        created_at: createdAt,
        updated_at: createdAt
      }]
    }));
    api.getConversation.and.returnValue(of({
      session_id: sessionId,
      conversation_id: sessionId,
      title: 'Saved conversation',
      created_at: createdAt,
      updated_at: createdAt,
      messages: [
        { role: 'user', content: 'Saved question' },
        {
          role: 'assistant',
          content: 'Saved answer [Page 12]',
          graph_trace: {
            nodes: ['contextualize_query', 'retrieve', 'generate'],
            hop_count: 1,
            sub_queries: ['saved aspect'],
            pages_covered: [4, 12],
            toc_hits: [{ heading: 'Appendix C', page_start: 12, page_end: 12 }],
            total_latency_ms: 3.2,
            retrieved_count: 4,
            reranked_count: 2,
            relevant_count: 2
          }
        }
      ]
    }));
    const fixture = TestBed.createComponent(ChatComponent);
    fixture.detectChanges();
    const text = fixture.nativeElement.textContent as string;
    expect(text).toContain('Sub-queries: saved aspect');
    expect(text).toContain('Follow-up hops 1');
    expect(text).toContain('Pages covered: 4, 12');
    expect(text).toContain('Appendix C');
    fixture.destroy();
  });

  it('shows extracted sections on a document card', () => {
    documents.loadDocuments.and.returnValue(of([{
      document_id: 'manual',
      filename: 'manual.pdf',
      file_type: 'pdf',
      sections: [{ heading: 'Appendix C', page_start: 10, page_end: 12 }]
    }]));
    const fixture = TestBed.createComponent(ChatComponent);
    fixture.detectChanges();
    const button = fixture.nativeElement.querySelector('.section-toggle') as HTMLButtonElement;
    expect(button.textContent).toContain('Sections (1)');
    button.click();
    fixture.detectChanges();
    const text = fixture.nativeElement.textContent as string;
    expect(text).toContain('Appendix C');
    expect(text).toContain('p. 10–12');
    fixture.destroy();
  });

  it('highlights the matching evidence card when a page badge is clicked', () => {
    const fixture = TestBed.createComponent(ChatComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;
    component.newChat();
    chat.sendMessage.and.returnValue(of({
      answer: 'See [Page 500].',
      sources: [{
        document_id: 'manual',
        filename: 'manual.pdf',
        page: 500,
        chunk_id: 'c500',
        score: 0.4,
        snippet: 'Executive severance',
        section_heading: 'Appendix C'
      }],
      session_id: sessionId,
      conversation_id: sessionId
    }));
    component.currentQuestion = 'What is the severance?';
    component.submitQuestion();
    fixture.detectChanges();
    const badge = fixture.nativeElement.querySelector('.page-badge') as HTMLButtonElement;
    expect(badge.textContent).toContain('p. 500');
    badge.click();
    fixture.detectChanges();
    const card = fixture.nativeElement.querySelector('.source-card.highlighted') as HTMLDetailsElement;
    expect(card).not.toBeNull();
    expect(card.open).toBeTrue();
    expect(card.textContent).toContain('Executive severance');
    fixture.destroy();
  });
});
