export interface DocumentSection {
  heading: string;
  page_start?: number | null;
  page_end?: number | null;
}

export interface Document {
  document_id: string;
  filename: string;
  file_type?: 'pdf' | 'csv';
  key?: string;
  pages?: number | null;
  chunks?: number | null;
  byte_size?: number | null;
  sections?: DocumentSection[];
}

export interface DocumentsResponse {
  documents: Document[];
}
