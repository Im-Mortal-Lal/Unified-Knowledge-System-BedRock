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
});
