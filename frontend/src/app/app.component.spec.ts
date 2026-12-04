import { TestBed } from '@angular/core/testing';
import { of } from 'rxjs';
import { ApiService } from './core/services/api.service';
import { ChatService } from './core/services/chat.service';
import { DocumentService } from './core/services/document.service';
import { AuthService } from './core/services/auth.service';
import { AppComponent } from './app.component';

describe('AppComponent', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AppComponent],
      providers: [
        {
          provide: ApiService,
          useValue: {
            getConversations: () => of({ conversations: [] })
          }
        },
        {
          provide: ChatService,
          useValue: { sendMessage: () => of({ answer: '', sources: [] }) }
        },
        {
          provide: DocumentService,
          useValue: {
            loadDocuments: () => of([]),
            errorMessage: ''
          }
        },
        {
          provide: AuthService,
          useValue: {
            restoreSession: () => of({}),
            sessionExpired$: of(),
            logout: () => of(undefined)
          }
        }
      ]
    }).compileComponents();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(AppComponent);
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('should render the application title', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('h1')?.textContent).toContain('Document AI');
  });

  it('should disclose masking limitations and history retention', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.privacy-notice')?.textContent).toContain(
      'detection is not exhaustive'
    );
    expect(compiled.querySelector('.privacy-notice')?.textContent).toContain(
      'delete it'
    );
  });

  it('should explain that a supported document is needed while allowing the user to type a question', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.empty-documents')?.textContent).toContain(
      'Upload a PDF or employee CSV to start chatting.'
    );
    expect(compiled.querySelector('.upload-document-button')).not.toBeNull();
    expect(compiled.querySelector<HTMLInputElement>('.composer input')?.disabled).toBeFalse();
    expect(compiled.querySelector<HTMLButtonElement>('.composer button')?.disabled).toBeFalse();
  });

  it('should default to general questions and offer optional PDF context', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    const contextToggle = compiled.querySelector<HTMLInputElement>(
      'input[name="useUploadedDocuments"]'
    );
    expect(contextToggle).not.toBeNull();
    expect(contextToggle?.checked).toBeFalse();
    expect(compiled.querySelector('.context-description')?.textContent).toContain(
      'General questions use the assistant’s knowledge'
    );
  });
});
