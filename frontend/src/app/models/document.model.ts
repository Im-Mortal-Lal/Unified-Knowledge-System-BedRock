export interface Document {
  document_id: string;
  filename: string;
  file_type?: 'pdf' | 'csv';
  key?: string;
}

export interface DocumentsResponse {
  documents: Document[];
}
