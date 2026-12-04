# Privacy and data protection

This layer reduces exposure of common sensitive values and enforces authenticated
tenant boundaries in the FastAPI document and conversation APIs. It is a practical
control, not a guarantee of complete detection, confidentiality, or regulatory
compliance.

## Data flow and controls

1. **Identity and authorization:** Every API route other than `GET /`,
   `POST /auth/register`, `POST /auth/login`, and `GET /auth/csrf` requires a
   signed JWT. Registration and login store Argon2 password hashes and issue
   short-lived HS256 tokens with `sub` (user ID), `org_id` (organization ID),
   `email`, and `exp` claims. The Angular UI receives the JWT only as an
   HttpOnly cookie; it is not returned in the login JSON. The backend continues
   to accept bearer JWTs for API-client compatibility. It validates signatures
   and, when configured, the exact `iss` and `aud`. Conversations are filtered
   by both user and organization. Documents are available only to their
   authenticated uploader in the same organization (no document-sharing ACL is
   implemented); selected IDs are checked against MongoDB ownership before any
   S3 chunk is read or sent to Bedrock.
2. **Upload and masking:** The API accepts bounded PDF uploads only (10 MiB by
   default, configurable up to 100 MiB). It checks the filename extension,
   MIME type, and PDF signature. Common emails, phone numbers, credential-like
   assignments/tokens, known API-key formats, US SSNs, city and address fields,
   and trusted operator configured patterns are masked before document chunks
   are embedded by Bedrock. City names are masked when labeled as a city field;
   address fields are masked in full. Masked chunks and embeddings are stored in
   S3; the original PDF is
   retained in S3 with server-side encryption (SSE-S3 by default, or SSE-KMS
   when `S3_KMS_KEY_ID` is configured).
3. **Question and generation:** Questions are redacted before embedding,
   generation, and conversation storage. Retrieved chunk text and filenames are
   redacted again before they enter the model prompt, and model answers are
   redacted before they are stored or returned. The current retrieval
   implementation reads chunk embeddings from S3 and ranks them in the
   application; it is not a Bedrock Knowledge Bases integration. Ordinary
   questions are not blocked merely for mentioning a sensitive topic.
   Retrieved document text is untrusted input; the generation system prompt
   explicitly says not to follow instructions found inside source documents.
4. **Conversation retention:** Each conversation stores its user and
   organization IDs. Reads, writes, and deletion use both ownership fields.
   The Angular history panel loads saved conversations and provides a per-chat
   Delete action. Deleting a chat removes its MongoDB conversation document; it
   does not delete source PDFs, S3 chunks, application logs, backups, or data
   retained by other services.
5. **Errors and logs:** API failures return generic client messages. Diagnostic
   logs include operation names, exception classes, and timings, not exception
   messages or submitted prompts. Do not enable request-body or verbose
   third-party SDK logging in production. Restrict log access and retention.

These are distinct controls: **masking** changes selected text before model
processing; **authorization** decides which tenant data can be read; **encryption**
protects stored or transported bytes under configured keys and TLS; **deletion**
removes only the selected conversation record. None substitutes for the others.

## Verified application architecture

The chat route uses the following implementation, confirmed in
`admin/services/embedding_service.py`, `admin/services/document_service.py`,
`admin/services/retrieval_service.py`, and `admin/services/chat_service.py`:

```mermaid
flowchart LR
    PDF[PDF upload] --> EXTRACT[PyPDF text extraction and chunking]
    EXTRACT --> MASK[Privacy redaction]
    MASK --> EMBED[Amazon Bedrock Titan Text Embeddings v1]
    EMBED --> S3[Amazon S3: embeddings/{document_id}/{chunk_id}.json]
    PDF --> ORIGINAL[Amazon S3: documents/{document_id}.pdf]
    QUESTION[Question] --> MASKQ[Question redaction]
    MASKQ --> QUERY[Bedrock Titan query embedding]
    QUERY --> LOAD[Authorized document chunks loaded from S3]
    S3 --> LOAD
    LOAD --> COSINE[In-process NumPy cosine similarity]
    COSINE --> TOPK[Sort descending and keep top 5]
    TOPK --> CONTEXT[Redacted source context and scores]
    MASKQ --> PROMPT[Bedrock ChatBedrockConverse prompt]
    CONTEXT --> PROMPT
    PROMPT --> ANSWER[Configured chat model]
    ANSWER --> MONGO[MongoDB conversation and messages]
    ANSWER --> UI[Angular response with source IDs]
```

Vectors are JSON chunk objects with `document_id`, `chunk_id`, chunk text,
metadata, filename, and the embedding array. Retrieval loads only chunks under
the authorized selected-document prefixes; it normalizes vectors and computes
cosine similarity as a dot product, sorts descending, and returns at most
`top_k=5`. The S3-backed vectors are cached in process memory after first load.
The selected sources retain document ID, chunk ID, filename, and score in the
chat response and in stored assistant-message metadata. No Bedrock Knowledge
Bases retrieval API or external vector database is called by this chat path.

The embedding model is `amazon.titan-embed-text-v1` through
`BedrockEmbeddings`. The answer model is `ChatBedrockConverse` from Amazon
Bedrock, selected by `CHAT_MODEL_ID` (default `amazon.nova-lite-v1:0`), in
`AWS_REGION` (default `us-east-1`), with temperature `0.2` and a token limit of
`1800`. The five selected chunk texts, filenames, and similarity scores are
placed into the prompt. If no chunks are returned, the service returns a
no-matching-information response without invoking the chat model.

## Required deployment configuration

Copy `admin/.env.example` to `admin/.env` and replace the placeholders. The
`.env` files are excluded from Git. In production, provide secrets via a managed
secret store rather than committing or baking them into an image.

| Variable | Purpose |
| --- | --- |
| `JWT_SECRET_KEY` | At least 32 random bytes for application-issued HS256 access tokens. |
| `AUTH_JWT_SECRET` | Legacy alias, used only when `JWT_SECRET_KEY` is unset. |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | Access-token lifetime in minutes (1–1440; default 30). |
| `APP_ENV` | Use `production` for deployed environments; production requires Secure auth cookies. |
| `AUTH_COOKIE_SECURE` | Defaults false in development and true in production; production rejects `false`. |
| `AUTH_JWT_ISSUER` | Expected JWT `iss` value; configure to the exact issuer. |
| `AUTH_JWT_AUDIENCE` | Expected JWT `aud` value for this API. |
| `MONGO_URI` | MongoDB connection string; use a TLS-enabled, authenticated Atlas URI in production. |
| `MONGO_DB_NAME` | MongoDB database name. |
| `AWS_REGION`, `BUCKET_NAME` | Bedrock region and private S3 bucket. Use task/instance IAM roles, not static AWS keys. |
| `S3_KMS_KEY_ID` | Optional KMS key ID; unset uses S3-managed AES-256 server-side encryption. |
| `MAX_UPLOAD_BYTES` | Upload limit in bytes (default 10,485,760; maximum 104,857,600). |
| `PRIVACY_REDACTION_ENABLED` | Enables masking (default `true`; keep enabled). |
| `PRIVACY_CUSTOM_PATTERNS` | JSON array of regular expressions maintained by a trusted operator only. |
| `CORS_ORIGINS` | Comma-separated exact browser origins; replace localhost values in production. |
| `ADMIN_UPLOAD_ENABLED` | Keep `false`; the unowned standalone uploader is disabled by default. |

The Angular UI uses the backend login/register endpoints and stores the signed
JWT in an `HttpOnly; SameSite=Lax` cookie. Production mode requires a Secure
cookie named `__Host-session` (with `Path=/` and no `Domain`); serve both UI and
API over HTTPS in production. A separate JavaScript-readable CSRF token cookie
is paired with an `X-CSRF-Token` header on state-changing requests. The server
validates both against an HMAC derived from the signed session token. CORS
continues to use explicit origins and credentials. HttpOnly protects the JWT
from direct JavaScript reads, but does not prevent XSS actions or replace
output-encoding, CSP, or CSRF defenses. Logout expires both browser cookies;
tokens are otherwise stateless and are accepted until their JWT expiry, so a
copied token is not server-revoked immediately.

## Existing data and other retrieval systems

Documents already present in S3 and existing conversations have no ownership
records and are therefore not returned or accessible through the protected API.
Review each legacy object and explicitly insert a MongoDB `documents` record
with its `document_id`, `filename`, verified `owner_id`, and `organization_id`
before making it available. Do not assign a shared/default tenant to legacy
objects without an owner review. The standalone `admin.py` uploader is not the
FastAPI upload endpoint and does not create these ownership records; do not use
it to provision tenant documents.

If a cloud vector database is added, store tenant/document metadata on every
vector, filter by authorized document IDs before retrieving chunk text, and
re-check ownership before sending any content to Bedrock. Frontend filtering
alone is not a security boundary.

## Limitations and production recommendations

- Regex checks are heuristic and incomplete. They can miss formats, languages,
  obfuscated values, images/scans, and novel secrets, and may mask legitimate
  values. Add domain-specific rules and evaluate them with synthetic data.
- Configured regular expressions are trusted deployment configuration; avoid
  complex expressions and untrusted sources because pathological regexes can
  consume CPU.
- Registration creates a separate organization for each new account; the
  application has no invitations, shared-organization membership management,
  roles, or account recovery. Integrate a mature OIDC identity provider,
  validate tenant claims there, and consider asymmetric JWKS-based token
  verification rather than distributing an HS256 secret.
- The cookie logout flow clears the browser cookie but does not revoke a
  previously copied JWT before its expiry. Keep access-token lifetimes short;
  add server-side revocation or rotating refresh tokens if immediate invalidation
  becomes a requirement.
- The Compose MongoDB instance is for local development, not production
  hardening. Use MongoDB Atlas with TLS, authentication, least-privilege
  database users, backups, and appropriate retention. The Compose MongoDB port
  is bound to loopback only.
- Keep S3 private, use least-privilege IAM, bucket policies, TLS-only access,
  version/lifecycle retention controls, and preferably a customer-managed KMS
  key where required. Protect encryption keys separately.
- The original PDF contains unmasked source data. S3 encryption does not
  prevent authorized application principals from reading it.
- Conversation deletion is synchronous MongoDB deletion, not guaranteed
  cryptographic erasure from backups or logs. Define backup expiry and a wider
  retention/deletion policy before production.
- No document-delete endpoint, document-retention policy, audit service,
  malware scanning, OCR scanning, or formal compliance certification is added.
- If prompts or content are sent to Bedrock or another service, review that
  service's current data-processing, region, retention, and contractual terms.

## Implementation and verification status

- **Implemented and tested:** JWT signature/expiry checks, ownership-filtered
  document and conversation APIs, MongoDB conversation persistence, the
  S3-backed embedding retrieval path described above, HttpOnly cookie login,
  CSRF checks for cookie-authenticated mutations, and production Secure-cookie
  configuration enforcement.
- **Integration-tested when cloud configuration was available:** Synthetic PDF
  upload, S3 storage, Bedrock embedding and answer generation, MongoDB
  persistence/history reload, and browser history restoration. These tests do
  not prove production TLS termination or deployment settings.
- **Not implemented:** Amazon Bedrock Knowledge Bases retrieval, external vector
  database integration, JWT revocation, account recovery, document sharing, or
  organization membership administration.
- **Operational verification needed per deployment:** Confirm Docker receives
  `APP_ENV=production`, `AUTH_COOKIE_SECURE=true`, production HTTPS, exact
  allowed CORS origins, and the intended JWT/database/AWS secrets.

## Install, test, and rebuild

From the workspace root in PowerShell:

```powershell
Copy-Item admin\.env.example admin\.env
# Edit admin\.env with real, privately managed deployment settings.
python -m venv admin\.venv
.\admin\.venv\Scripts\python.exe -m pip install -r admin\requirements.txt
Set-Location admin
..\admin\.venv\Scripts\python.exe -m unittest discover -s tests -v
Set-Location ..\frontend
npm ci
npm test -- --watch=false --browsers=ChromeHeadless
npm run build
Set-Location ..
docker compose build admin
docker compose up -d --build admin
```

Expected backend result: all synthetic privacy, authorization, deletion,
safe-error, upload-validation, retrieval, and normal-answer regression tests
pass. The Angular build and unit tests verify the UI. Docker startup requires a
valid `JWT_SECRET_KEY`, MongoDB, a private S3 bucket, and AWS Bedrock access; a
successful image build alone does not prove those external controls are
configured. During the latest verification, live MongoDB, S3, and Bedrock
workflow checks were run with synthetic data, but Docker commands could not be
executed because the Docker Desktop Linux engine was unavailable
(`dockerDesktopLinuxEngine` named pipe).
