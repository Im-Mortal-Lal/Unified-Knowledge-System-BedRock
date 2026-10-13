import { Injectable } from '@angular/core';
import { catchError, finalize, map, Observable, of } from 'rxjs';
import { ApiService } from './api.service';
import { Document } from '../../models/document.model';

@Injectable({
  providedIn: 'root'
})
export class DocumentService {
  loadingDocuments = false;
  errorMessage = '';

  constructor(private apiService: ApiService) {}

  loadDocuments(): Observable<Document[]> {
    this.loadingDocuments = true;
    this.errorMessage = '';

    return this.apiService.getDocuments().pipe(
      map((response) => response.documents ?? []),
      catchError((error) => {
        this.errorMessage = error.status === 401
          ? 'Sign in is required to access private documents.'
          : error.status === 503
            ? 'Private access is not configured. Contact your administrator.'
            : 'Unable to load documents.';
        return of([]);
      }),
      finalize(() => {
        this.loadingDocuments = false;
      })
    );
  }
}
