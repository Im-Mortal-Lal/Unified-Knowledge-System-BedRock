import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { Observable, Subject, map, switchMap, tap, throwError } from 'rxjs';
import { environment } from '../../../environments/environment';

interface AuthResponse {
  expires_in: number;
  csrf_token: string;
  user: AuthUser;
}

interface CsrfResponse {
  csrf_token: string | null;
}

export interface AuthUser {
  user_id: string;
  organization_id: string;
  email: string;
}

@Injectable({
  providedIn: 'root'
})
export class AuthService {
  private csrfToken: string | null = null;
  private authenticated = false;
  private readonly expiredSessionSubject = new Subject<void>();
  readonly sessionExpired$ = this.expiredSessionSubject.asObservable();

  constructor(private readonly http: HttpClient) {}

  getCsrfToken(): string | null {
    return this.csrfToken;
  }

  isAuthenticated(): boolean {
    return this.authenticated;
  }

  restoreSession(): Observable<AuthUser> {
    return this.fetchCsrfToken().pipe(
      switchMap((csrfToken) => {
        if (!csrfToken) {
          return throwError(() => new HttpErrorResponse({
            status: 401,
            statusText: 'A valid sign-in is required.'
          }));
        }
        this.csrfToken = csrfToken;
        return this.getCurrentUser().pipe(
          tap(() => {
            this.authenticated = true;
          })
        );
      })
    );
  }

  login(email: string, password: string): Observable<AuthResponse> {
    return this.authenticate('/auth/login', email, password);
  }

  register(email: string, password: string): Observable<AuthResponse> {
    return this.authenticate('/auth/register', email, password);
  }

  getCurrentUser(): Observable<AuthUser> {
    return this.http.get<AuthUser>(`${environment.apiUrl}/auth/me`, {
      withCredentials: true
    });
  }

  logout(): Observable<void> {
    return this.http.post<void>(
      `${environment.apiUrl}/auth/logout`,
      {},
      { withCredentials: true }
    ).pipe(
      map(() => undefined),
      tap(() => this.clearSession())
    );
  }

  expireSession(): void {
    this.clearSession();
    this.expiredSessionSubject.next();
  }

  private authenticate(
    endpoint: string,
    email: string,
    password: string
  ): Observable<AuthResponse> {
    return this.http.post<AuthResponse>(
      `${environment.apiUrl}${endpoint}`,
      { email, password },
      { withCredentials: true }
    ).pipe(
      tap((response) => {
        this.csrfToken = response.csrf_token;
        this.authenticated = true;
      })
    );
  }

  private fetchCsrfToken(): Observable<string | null> {
    return this.http.get<CsrfResponse>(`${environment.apiUrl}/auth/csrf`, {
      withCredentials: true
    }).pipe(
      map((response) => response.csrf_token)
    );
  }

  private clearSession(): void {
    this.csrfToken = null;
    this.authenticated = false;
  }
}
