import { HttpErrorResponse, HttpInterceptorFn } from '@angular/common/http';
import { inject } from '@angular/core';
import { catchError, throwError } from 'rxjs';
import { environment } from '../../../environments/environment';
import { AuthService } from '../services/auth.service';

export const authInterceptor: HttpInterceptorFn = (request, next) => {
  const authService = inject(AuthService);
  const isApiRequest = request.url.startsWith(environment.apiUrl);
  const isStateChanging = !['GET', 'HEAD', 'OPTIONS'].includes(request.method);
  const csrfToken = authService.getCsrfToken();
  const authenticatedRequest = isApiRequest && isStateChanging && csrfToken
    ? request.clone({ setHeaders: { 'X-CSRF-Token': csrfToken } })
    : request;

  return next(authenticatedRequest).pipe(
    catchError((error: unknown) => {
      if (
        error instanceof HttpErrorResponse &&
        error.status === 401 &&
        authService.isAuthenticated()
      ) {
        authService.expireSession();
      }
      return throwError(() => error);
    })
  );
};
