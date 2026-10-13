import { TestBed } from '@angular/core/testing';
import { HttpClient, provideHttpClient, withInterceptors } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { authInterceptor } from '../interceptors/auth.interceptor';
import { environment } from '../../../environments/environment';
import { AuthService } from './auth.service';

describe('AuthService cookie authentication', () => {
  let authService: AuthService;
  let httpTesting: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(withInterceptors([authInterceptor])),
        provideHttpClientTesting()
      ]
    });
    authService = TestBed.inject(AuthService);
    httpTesting = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpTesting.verify());

  it('restores an HttpOnly-cookie session and keeps the CSRF token in memory', () => {
    let restoredUser = '';
    authService.restoreSession().subscribe((user) => {
      restoredUser = user.user_id;
    });

    const csrfRequest = httpTesting.expectOne(`${environment.apiUrl}/auth/csrf`);
    expect(csrfRequest.request.withCredentials).toBeTrue();
    csrfRequest.flush({ csrf_token: 'synthetic-csrf-token' });

    const identityRequest = httpTesting.expectOne(`${environment.apiUrl}/auth/me`);
    expect(identityRequest.request.withCredentials).toBeTrue();
    expect(identityRequest.request.headers.has('Authorization')).toBeFalse();
    identityRequest.flush({
      user_id: 'synthetic-user',
      organization_id: 'synthetic-org',
      email: 'synthetic@example.invalid'
    });

    expect(restoredUser).toBe('synthetic-user');
    expect(authService.isAuthenticated()).toBeTrue();
    expect(authService.getCsrfToken()).toBe('synthetic-csrf-token');
  });

  it('attaches CSRF headers but never stores or sends a bearer token', () => {
    authService.login('synthetic@example.invalid', 'synthetic-password').subscribe();
    const loginRequest = httpTesting.expectOne(`${environment.apiUrl}/auth/login`);
    expect(loginRequest.request.withCredentials).toBeTrue();
    expect(loginRequest.request.headers.has('Authorization')).toBeFalse();
    loginRequest.flush({
      expires_in: 1800,
      csrf_token: 'synthetic-csrf-token',
      user: {
        user_id: 'synthetic-user',
        organization_id: 'synthetic-org',
        email: 'synthetic@example.invalid'
      }
    });

    const chatResponse: unknown = {};
    TestBed.inject(HttpClient).post(
      `${environment.apiUrl}/chat`,
      chatResponse,
      { withCredentials: true }
    ).subscribe();
    const chatRequest = httpTesting.expectOne(`${environment.apiUrl}/chat`);
    expect(chatRequest.request.headers.get('X-CSRF-Token')).toBe('synthetic-csrf-token');
    expect(chatRequest.request.headers.has('Authorization')).toBeFalse();
    chatRequest.flush({});
  });

  it('clears the authenticated state when logout succeeds', () => {
    authService.login('synthetic@example.invalid', 'synthetic-password').subscribe();
    httpTesting.expectOne(`${environment.apiUrl}/auth/login`).flush({
      expires_in: 1800,
      csrf_token: 'synthetic-csrf-token',
      user: {
        user_id: 'synthetic-user',
        organization_id: 'synthetic-org',
        email: 'synthetic@example.invalid'
      }
    });

    authService.logout().subscribe();
    const logoutRequest = httpTesting.expectOne(`${environment.apiUrl}/auth/logout`);
    expect(logoutRequest.request.headers.get('X-CSRF-Token')).toBe('synthetic-csrf-token');
    logoutRequest.flush({ status: 'success' });

    expect(authService.isAuthenticated()).toBeFalse();
    expect(authService.getCsrfToken()).toBeNull();
  });
});
