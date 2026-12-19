export interface Source {
  document_id: string;
  chunk_id?: string;
  citation_label?: string;
  filename?: string;
  page?: number | string | null;
  score?: number;
  snippet?: string;
  section_heading?: string;
}
