"""Sample technical corpus used by the 100-question eval.

Each fact is a unique sentence. The eval questions quote those facts so Recall@k
can be scored by checking whether a retrieved chunk contains the gold snippet.
"""

DOCUMENTS = [
    {
        "filename": "rag_pipeline.pdf",
        "title": "Document AI Retrieval Pipeline",
        "pages": [
            [
                "The Document AI ingestion service extracts PDF text with page numbers before chunking.",
                "Recursive chunking uses a default window of 1000 characters and 200 characters of overlap.",
                "Each chunk stores a document_id, chunk_id, filename, page number, and raw text.",
                "Amazon S3 keeps the original PDF under the documents prefix for later download.",
                "MongoDB Atlas records document ownership with owner_id and organization_id.",
            ],
            [
                "Query embeddings are generated with Amazon Bedrock Titan or the local hashing fallback.",
                "The local hashing embedder uses a 384-dimensional signed feature vector.",
                "FAISS IndexFlatIP ranks L2-normalized vectors so inner product equals cosine similarity.",
                "The FastAPI chat route requests the top 8 chunks for interactive document questions.",
                "Privacy redaction masks emails, phone numbers, and credential-like strings before embedding.",
            ],
            [
                "A standalone search query is built from chat history before the first FAISS lookup.",
                "Follow-up questions that use pronouns such as its or that are rewritten with the prior user turn.",
                "Retrieved chunks are graded for relevance before the answer generator is allowed to run.",
                "If grading rejects every chunk, the rewrite node broadens the query and retrieval runs again.",
                "The rewrite loop is capped at two retries so a bad query cannot spin forever.",
            ],
            [
                "Generated answers must stay grounded in the graded document chunks.",
                "Each citation returns document_id, filename, page, chunk_id, score, and a short snippet.",
                "The Angular client still reads answer, sources, session_id, and conversation_id.",
                "LangGraph MemorySaver stores node state under the conversation thread_id.",
                "Graph trace metadata reports which nodes ran and how many rewrites were used.",
            ],
        ],
    },
    {
        "filename": "faiss_indexing.pdf",
        "title": "FAISS Indexing Notes",
        "pages": [
            [
                "FAISS indexes in this project are persisted per document under the data/faiss directory.",
                "Each persisted index has a matching metadata JSON file with chunk text and embeddings.",
                "If a FAISS file is missing, retrieval rebuilds the index from stored chunk records.",
                "IndexFlatIP is an exact inner-product index and does not train a coarse quantizer.",
                "Zero query vectors are rejected before FAISS search and return no hits.",
            ],
            [
                "Document vectors are cached in process memory after the first S3 or local load.",
                "Clearing the document cache forces the next query to reload chunk JSON records.",
                "A workspace can search several document indexes by concatenating their chunk lists.",
                "Top-k selection uses FAISS search rather than a Python loop over cosine scores.",
                "The eval harness measures retrieval latency around embedding plus FAISS search only.",
            ],
            [
                "Chunk embeddings are written to S3 as JSON objects under embeddings/document_id/.",
                "Local development can store the same key layout on disk when STORAGE_BACKEND=local.",
                "The FAISS metadata file repeats the embedding so an index can be rebuilt offline.",
                "Search scores returned to the API are FAISS inner-product values after normalization.",
                "A dimension mismatch between the query vector and the index yields an empty result.",
            ],
            [
                "Re-uploading a document writes a new document_id and a new FAISS index file.",
                "The retrieval service never mixes chunks whose stored document_id does not match the key.",
                "FAISS persistence is best-effort; a write failure still leaves S3 chunks searchable.",
                "Unit tests build tiny two-dimensional indexes to check ranking without Bedrock.",
                "The sample eval corpus is indexed with the same PDF, chunk, embed, and FAISS path.",
            ],
        ],
    },
    {
        "filename": "ingestion_storage.pdf",
        "title": "Ingestion and Storage",
        "pages": [
            [
                "PDF uploads must start with the %PDF- header or the API rejects the file.",
                "CSV uploads require a header row and UTF-8 encoding.",
                "The maximum upload size defaults to 10 MiB and is controlled by MAX_UPLOAD_BYTES.",
                "Employee CSV rows are serialized as labeled fields before chunking.",
                "Invalid CSV column counts raise an invalid-document error before any embedding call.",
            ],
            [
                "Original PDFs are stored with AES256 server-side encryption unless a KMS key is set.",
                "S3_KMS_KEY_ID switches uploads to aws:kms encryption.",
                "Document listing returns only files owned by the signed-in user and organization.",
                "A selected document from another organization is rejected before retrieval starts.",
                "The health route GET / reports that the PDF RAG Backend is running.",
            ],
            [
                "Conversation records keep at most 100 messages and trim older turns automatically.",
                "Chat history sent to the model is limited by CHAT_HISTORY_MAX_MESSAGES and CHAT_HISTORY_MAX_CHARS.",
                "Session identifiers are the string form of the MongoDB conversation ObjectId.",
                "Cookie-authenticated writes require a matching CSRF token header.",
                "JWT secrets must contain at least 32 bytes of entropy.",
            ],
            [
                "The in-memory Mongo fallback is used for tests when MONGO_BACKEND=memory.",
                "Production refuses to start conversation storage without MONGO_URI.",
                "Local object storage writes documents and embeddings under LOCAL_STORAGE_DIR.",
                "Docker Compose publishes the FastAPI backend on port 8003.",
                "The Angular development server talks to the API at http://localhost:8003.",
            ],
        ],
    },
    {
        "filename": "conversational_rag.pdf",
        "title": "Conversational Agentic RAG",
        "pages": [
            [
                "The LangGraph state machine starts at contextualize_query for every document question.",
                "contextualize_query decides whether retrieval is needed for the current turn.",
                "Small-talk turns such as thanks can skip FAISS retrieval and go straight to generate.",
                "The retrieve node embeds the standalone query and calls FAISS top-k search.",
                "grade_documents marks each chunk relevant or irrelevant for the standalone query.",
            ],
            [
                "The decide_to_generate edge sends relevant results to generate.",
                "When no chunk passes grading, decide_to_generate routes to rewrite_query.",
                "rewrite_query increments rewrite_count and returns control to retrieve.",
                "After max_rewrites failed grades, generate returns the no-match document answer.",
                "TypedDict state keeps rewrite_count, graded_chunks, and trace on every hop.",
            ],
            [
                "Offline grading uses retrieval score and lexical overlap instead of an LLM judge.",
                "A chunk with retrieval score at least 0.18 is treated as relevant by the fallback grader.",
                "LLM grading is used only when credentials exist and GRADE_BACKEND is auto or llm.",
                "The generate node attaches structured citations after writing the answer.",
                "A lightweight grounding check looks for token overlap between the answer and chunks.",
            ],
            [
                "MongoDB conversation history and the LangGraph checkpointer are stored separately.",
                "thread_id for the checkpointer is the same conversation_id returned by /chat.",
                "SQLite checkpointing is enabled with LANGGRAPH_CHECKPOINT=sqlite.",
                "The FastAPI response includes graph_trace without removing older source fields.",
                "Follow-up questions reuse the same owned session history and never another user's thread.",
            ],
        ],
    },
    {
        "filename": "evaluation_metrics.pdf",
        "title": "Retrieval Evaluation Metrics",
        "pages": [
            [
                "The offline eval set contains exactly 100 questions grounded in the sample PDF corpus.",
                "Recall@5 counts a hit when any of the top five chunks contains the gold evidence snippet.",
                "Recall@3 uses the same snippet match over the first three retrieved chunks.",
                "p50 retrieval latency is the median of per-question embed-plus-FAISS times.",
                "p95 retrieval latency uses the nearest-rank percentile of those same timings.",
            ],
            [
                "The eval runner writes measured retrieval numbers to results/retrieval_eval.json.",
                "RAGAS faithfulness is recorded as not measured unless an LLM judge actually runs.",
                "The unmeasured faithfulness reason is exactly: not yet measured; requires LLM API credentials.",
                "End-to-end LLM answer latency is left unmeasured when generation never calls a model.",
                "Local hashing embeddings keep the 100-question run reproducible without paid API keys.",
            ],
            [
                "Gold snippets are copied from the sample PDF sentences, not paraphrased.",
                "The eval indexes sample_docs through process_pdf and the production chunk settings.",
                "Each question names the source filename and page that contain the gold snippet.",
                "A miss is recorded when the gold snippet is absent from the retrieved top-k texts.",
                "The harness fails if the dataset does not contain exactly 100 questions.",
            ],
            [
                "pytest covers PDF parsing, FAISS ranking, citations, history rewrite, and the LangGraph loop.",
                "The rewrite-loop test forces a failed first grade so rewrite_query must run.",
                "FastAPI endpoint tests use local storage and in-memory Mongo instead of live AWS.",
                "Measured Recall@5 in the README must match the JSON written by the eval runner.",
                "Historical live Bedrock evaluation files remain under the evaluation directory.",
            ],
        ],
    },
]


def iter_facts():
    for document in DOCUMENTS:
        for page_number, sentences in enumerate(document["pages"], start=1):
            for sentence in sentences:
                yield {
                    "filename": document["filename"],
                    "title": document["title"],
                    "page": page_number,
                    "snippet": sentence,
                }
