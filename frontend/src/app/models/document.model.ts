export interface Document {
  document_id: string;
  filename: string;
  file_type?: 'pdf' | 'csv';
  key?: string;
  pages?: number | null;
  chunks?: number | null;
  byte_size?: number | null;
}

export interface DocumentsResponse {
  documents: Document[];
}
