export interface Document {
  document_id: string;
  filename: string;
  key?: string;
}

export interface DocumentsResponse {
  documents: Document[];
}
