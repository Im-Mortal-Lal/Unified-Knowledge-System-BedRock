# Backend chat sessions

## Architecture and persistence

FastAPI authenticates every private endpoint with the existing JWT cookie and derives
the owner and organization from that verified identity. A conversation is a MongoDB
document in the existing `conversations` collection. Its `session_id` is the stable
string form of its MongoDB `_id`; `conversation_id` remains an API compatibility alias.
Every database read and write is scoped by both `owner_id` and `organization_id`.

Messages are embedded in the conversation document to preserve the existing schema
and atomically persist each successful user/assistant exchange in order. Every message
has a `message_id`, role, content, and UTC timestamp; assistant messages also store
the returned source citations. The collection retains only the latest 100 messages
(50 complete exchanges), so the document does not grow without limit. This fixed cap
bounds user message storage at the API's 10,000-character request limit and keeps the
document comfortably below MongoDB's 16 MiB BSON document limit. MongoDB indexes
include a sparse unique `session_id` index and a compound owner/organization/recent-
activity index. Existing conversations without `session_id` continue to be accessible
using their ObjectId string.

For each chat request, the backend loads at most the configured recent history from
that same owned session before generating a response. The default context limit is
12 messages and 12,000 characters (`CHAT_HISTORY_MAX_MESSAGES` and
`CHAT_HISTORY_MAX_CHARS`). The history is included once, separately from the current
question. It helps resolve follow-up references but is explicitly not treated as
verified evidence. Document questions still retrieve selected, authorized document
chunks through the current S3-backed vector cache and cosine similarity pipeline.
The exchange is appended atomically only after generation succeeds; model failures
do not persist a fabricated assistant response. Persistence is not transactional
with the Bedrock call, so a database failure after generation returns an error and
the user can retry.

The repository has no Bedrock Knowledge Base ID or Knowledge Bases retrieval path
configured. RAG therefore continues using S3-backed vectors and in-process cosine
ranking. Migration to a Bedrock Knowledge Base/vector store is intentionally gated
until its configured resource ID and synchronized data source are available.

## API

### Document uploads and employee-record counts

`POST /documents` accepts authenticated PDF and UTF-8 CSV files. Originals and
the existing searchable chunks are stored in S3; document ownership and the
original S3 key are registered in MongoDB. CSV ingestion embeds serialized rows
using the existing embedding provider and chunking configuration. A successful
CSV upload response includes the parsed record count.

When `use_documents` is true, `/chat` requires selected document IDs and checks
each against the authenticated user's owner and organization before reading it.
Employee-count and department/location breakdown questions are calculated from
all selected, authorized original employee files rather than the semantic
top-K chunks. CSV headers such as `employee_id`, `name`, `department`,
`location`, and `status` (plus common aliases) are recognized. Stable employee
IDs are used for deduplication; records without IDs are matched by name and
reported as estimates. Known inactive statuses are excluded from current
employee totals. If status is absent, counts of "present/current" employees
are explicitly reported as counts of listed records, not verified active
employees.

PDF aggregation supports extractable tables and labeled rows. Scanned PDFs,
unrecognized layouts, conflicting records, and rows without identifiers are
reported as limitations rather than silently treated as complete. S3 objects
without an authorized MongoDB document record are never counted. The UI turns
document context on when authorized documents load, displays the context state,
and requires at least one selected file before sending a document-context
question.

Example CSV:

```csv
employee_id,name,department,location,status
E001,Ada Lovelace,Engineering,London,Active
```

All routes below require the existing authenticated session cookie (or the
backend's supported bearer-token authentication). Cookie-authenticated
state-changing requests also require the existing CSRF header.

Create a session:

```http
POST /conversations
Content-Type: application/json

{}
```

Response includes `session_id`, the compatible `conversation_id` alias, title, and
UTC creation/activity timestamps.

List all sessions newest activity first, or request an optional page of up to 100:

```http
GET /conversations?limit=50&offset=0
```

Load a session and its ordered messages:

```http
GET /conversations/{session_id}
```

Send a message with the stable session ID. `conversation_id` remains accepted for
older clients; if both identifiers are supplied, they must match.

```http
POST /chat
Content-Type: application/json

{
  "session_id": "650000000000000000000001",
  "question": "What are its exceptions?",
  "document_ids": ["owned-document-id"],
  "use_documents": true
}
```

Successful responses include the stable ID under both names:

```json
{
  "session_id": "650000000000000000000001",
  "conversation_id": "650000000000000000000001",
  "answer": "The policy lists two exceptions.",
  "sources": []
}
```

Rename and delete an owned session:

```http
PATCH /conversations/{session_id}
Content-Type: application/json

{"title": "Policy questions"}

DELETE /conversations/{session_id}
```

Unknown, malformed, and another user's session IDs return the same not-found result
for protected session operations.

## Rebuild, run, and test (PowerShell)

Run commands from the repository root:

```powershell
docker compose build admin
docker compose up -d admin
docker compose exec -T -w /app admin env -u JWT_SECRET_KEY python -m unittest discover -s tests -v
```

Run the Angular production build:

```powershell
Set-Location frontend
npm run build
```

Start the Angular development server:

```powershell
Set-Location frontend
npm run start
```
