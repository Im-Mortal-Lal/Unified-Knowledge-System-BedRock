import logging
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from services.auth_service import (
    UserContext,
    clear_session_cookies,
    create_csrf_token,
    get_session_token,
    require_current_user,
    set_csrf_cookie,
    set_session_cookies,
)
from services.chat_service import generate_answer, generate_general_answer
from services.conversation_service import (
    add_exchange,
    create_conversation,
    delete_conversation,
    get_all_conversations,
    get_conversation,
    get_conversation_context,
    update_conversation_title,
)
from services.document_access_service import (
    delete_accessible_document,
    get_accessible_documents,
    get_accessible_document_ids,
    list_accessible_documents,
    register_document,
)
from services.document_service import InvalidDocumentError, process_document
from services.embedding_service import EmbeddingRateLimitError
from services.employee_aggregation_service import (
    aggregate_employee_records,
    is_employee_count_question,
)
from services.mongodb_service import check_mongodb
from services.privacy_service import redact_sensitive_data
from services.user_service import (
    EmailAlreadyRegistered,
    authenticate_user,
    normalize_email,
    register_user,
    user_identity,
)


# ============================================================
# FASTAPI
# ============================================================

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
if MAX_UPLOAD_BYTES < 1 or MAX_UPLOAD_BYTES > 100 * 1024 * 1024:
    raise RuntimeError("MAX_UPLOAD_BYTES must be between 1 byte and 100 MiB")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    document_ids: list[str] = Field(default_factory=list, max_length=100)
    use_documents: bool | None = None
    session_id: str | None = Field(default=None, max_length=64)
    conversation_id: str | None = Field(default=None, max_length=64)


class ConversationTitleRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class CredentialsRequest(BaseModel):
    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=128)


app = FastAPI(
    title="PDF RAG Backend",
    version="1.0"
)


@app.middleware("http")
async def authenticate_requests(request: Request, call_next):
    if request.url.path in {
        "/",
        "/auth/register",
        "/auth/login",
        "/auth/csrf",
    }:
        return await call_next(request)
    try:
        request.state.user = require_current_user(request)
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def invalid_request_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content={"detail": "The request is invalid."},
    )


# ============================================================
# CORS
# ============================================================

origins = list(
    dict.fromkeys(
        [
            "http://localhost:4200",
            "http://127.0.0.1:4200",
            "http://localhost:5173",
            *(
                origin.strip()
                for origin in os.getenv("CORS_ORIGINS", "").split(",")
                if origin.strip()
            ),
        ]
    )
)


app.add_middleware(

    CORSMiddleware,

    allow_origins=origins,

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]

)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def health_check():

    return {

        "status": "running",

        "service": "PDF RAG Backend"

    }


@app.post("/auth/register", status_code=201)
def register(data: CredentialsRequest, response: Response):
    try:
        user = register_user(data.email, data.password)
        identity, session_token, csrf_token = user_identity(user)
        set_session_cookies(response, session_token, csrf_token)
        return {**identity, "csrf_token": csrf_token}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except EmailAlreadyRegistered:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        ) from None
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Account registration failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="The account could not be created.",
        ) from None


@app.post("/auth/login")
def login(data: CredentialsRequest, response: Response):
    try:
        normalize_email(data.email)
        user = authenticate_user(data.email, data.password)
        if not user:
            raise HTTPException(
                status_code=401,
                detail="Email or password is incorrect.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        identity, session_token, csrf_token = user_identity(user)
        set_session_cookies(response, session_token, csrf_token)
        return {**identity, "csrf_token": csrf_token}
    except InvalidDocumentError:
        raise HTTPException(
            status_code=401,
            detail="Email or password is incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Account login failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Sign-in is temporarily unavailable.",
        ) from None


@app.get("/auth/csrf")
def get_csrf(request: Request, response: Response):
    session_token = get_session_token(request)
    if not session_token:
        return {"csrf_token": None}
    try:
        require_current_user(request)
        csrf_token = create_csrf_token(session_token)
        set_csrf_cookie(response, csrf_token)
        return {"csrf_token": csrf_token}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("CSRF token initialization failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="The service is temporarily unavailable.",
        ) from None


@app.post("/auth/logout")
def logout(response: Response):
    clear_session_cookies(response)
    return {"status": "success"}


@app.get("/auth/me")
def current_identity(request: Request):
    user: UserContext = request.state.user
    return {
        "user_id": user.user_id,
        "organization_id": user.organization_id,
        "email": user.email,
    }


# ============================================================
# MONGODB TEST
# ============================================================

@app.get("/mongodb-test")
def mongodb_test(request: Request):

    try:

        check_mongodb()

        return {

            "status": "success",

            "message":
                "MongoDB connection successful"

        }

    except Exception as exc:

        logger.error("MongoDB health check failed (%s)", type(exc).__name__)

        raise HTTPException(

            status_code=500,

            detail="The service is temporarily unavailable."

        )


# ============================================================
# LIST EXISTING DOCUMENTS
# ============================================================

@app.get("/documents")
def get_documents(request: Request):

    try:

        return {

            "documents":
                list_accessible_documents(request.state.user)

        }

    except Exception as exc:

        logger.error("Document listing failed (%s)", type(exc).__name__)

        raise HTTPException(

            status_code=500,

            detail="The service is temporarily unavailable."

        )


@app.delete("/documents/{document_id}")
def remove_document(document_id: str, request: Request):
    try:
        deleted = delete_accessible_document(document_id, request.state.user)
    except Exception as exc:
        logger.error("Document deletion failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="The document could not be deleted.",
        ) from None
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "success", "document_id": document_id}


# ============================================================
# UPLOAD DOCUMENT
# ============================================================

@app.post("/documents")
async def upload_document(

    request: Request,
    file: UploadFile = File(...)

):

    filename = Path((file.filename or "").replace("\\", "/")).name
    filename = "".join(character for character in filename if character.isprintable())[:255]
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".csv"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and CSV files are allowed.",
        )

    accepted_types = (
        {"application/pdf"}
        if extension == ".pdf"
        else {
            "text/csv",
            "application/csv",
            "application/vnd.ms-excel",
            "text/plain",
            "application/octet-stream",
        }
    )
    if file.content_type not in accepted_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid content type for {extension[1:].upper()} file.",
        )

    try:
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="The file exceeds the maximum upload size.",
            )
        if extension == ".pdf" and not file_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid PDF.",
            )

        result = process_document(

            file_bytes=file_bytes,

            filename=filename

        )

        register_document(
            result["document_id"],
            filename,
            request.state.user,
            pages=result.get("pages"),
            chunks=result.get("chunks"),
            byte_size=len(file_bytes),
        )

        return {

            "status": "success",

            "data": result

        }


    except HTTPException:
        raise
    except InvalidDocumentError:
        raise HTTPException(
            status_code=400,
            detail="The file is invalid or could not be parsed.",
        ) from None
    except EmbeddingRateLimitError as exc:
        logger.warning("Document upload throttled by Bedrock")
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except Exception as exc:

        logger.error("Document upload failed (%s)", type(exc).__name__)

        raise HTTPException(

            status_code=500,

            detail="The document could not be processed."

        )


# ============================================================
# CREATE NEW CONVERSATION
# ============================================================

@app.post("/conversations")
def create_new_conversation(request: Request):

    try:

        conversation = create_conversation("New Chat", request.state.user)

        return {
            "conversation_id":
                conversation.get("session_id", str(conversation["_id"])),
            "session_id":
                conversation.get("session_id", str(conversation["_id"])),
            "title":
                conversation["title"],
            "created_at": conversation.get("created_at"),
            "updated_at": conversation.get("updated_at"),
        }

    except Exception as exc:

        logger.error("Conversation creation failed (%s)", type(exc).__name__)

        raise HTTPException(

            status_code=500,

            detail="The service is temporarily unavailable."

        )


# ============================================================
# LIST CONVERSATIONS
# ============================================================

@app.get("/conversations")
def list_conversations(
    request: Request,
    limit: int | None = None,
    offset: int = 0,
):
    if (limit is not None and (limit < 1 or limit > 100)) or offset < 0:
        raise HTTPException(status_code=400, detail="Pagination values are invalid.")

    try:

        return {

            "conversations":
                get_all_conversations(request.state.user, limit=limit, offset=offset)

        }

    except Exception as exc:

        logger.error("Conversation listing failed (%s)", type(exc).__name__)

        raise HTTPException(

            status_code=500,

            detail="The service is temporarily unavailable."

        )


# ============================================================
# GET SINGLE CONVERSATION
# ============================================================

@app.get(
    "/conversations/{conversation_id}"
)
def get_single_conversation(
    conversation_id: str,
    request: Request,
):

    try:

        conversation = get_conversation(

            conversation_id,
            request.state.user,

        )


        if not conversation:

            raise HTTPException(

                status_code=404,

                detail=
                    "Conversation not found"

            )


        return conversation


    except HTTPException:

        raise


    except Exception as exc:

        logger.error("Conversation retrieval failed (%s)", type(exc).__name__)

        raise HTTPException(

            status_code=500,

            detail="The service is temporarily unavailable."

        )


@app.patch("/conversations/{conversation_id}")
def rename_conversation(
    conversation_id: str,
    data: ConversationTitleRequest,
    request: Request,
):
    title = redact_sensitive_data(data.title.strip())
    if not title:
        raise HTTPException(status_code=400, detail="A conversation title is required.")
    try:
        update_conversation_title(conversation_id, title, request.state.user)
        return {"session_id": conversation_id, "title": title}
    except ValueError:
        raise HTTPException(status_code=404, detail="Conversation not found.") from None
    except Exception as exc:
        logger.error("Conversation rename failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="The service is temporarily unavailable.",
        ) from None


# ============================================================
# DELETE CONVERSATION
# ============================================================

@app.delete(
    "/conversations/{conversation_id}"
)
def remove_conversation(
    conversation_id: str,
    request: Request,
):

    try:

        deleted = delete_conversation(

            conversation_id,
            request.state.user,

        )


        if not deleted:

            raise HTTPException(

                status_code=404,

                detail=
                    "Conversation not found"

            )


        return {

            "status": "success",

            "message":
                "Conversation deleted"

        }


    except HTTPException:

        raise


    except Exception as exc:

        logger.error("Conversation deletion failed (%s)", type(exc).__name__)

        raise HTTPException(

            status_code=500,

            detail="The service is temporarily unavailable."

        )


# ============================================================
# CHAT
# ============================================================

@app.post("/chat")
async def chat(data: ChatRequest, request: Request):
    user = request.state.user
    try:
        question = redact_sensitive_data(data.question.strip())
        if not question:
            raise HTTPException(status_code=400, detail="Question is required.")
        if (
            data.session_id
            and data.conversation_id
            and data.session_id != data.conversation_id
        ):
            raise HTTPException(
                status_code=400,
                detail="Conflicting session identifiers were supplied.",
            )
        conversation_id = data.session_id or data.conversation_id
        use_documents = (
            data.use_documents
            if data.use_documents is not None
            else bool(data.document_ids)
        )
        if use_documents:
            if not data.document_ids:
                raise HTTPException(
                    status_code=400,
                    detail="Select at least one document or turn off document context.",
                )
            document_ids = get_accessible_document_ids(data.document_ids, user)
            if document_ids is None:
                raise HTTPException(
                    status_code=404,
                    detail="A selected document was not found or is not accessible.",
                )
        else:
            document_ids = []

        conversation_history = []
        if conversation_id:
            if not get_conversation(conversation_id, user):
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )
            conversation_history = get_conversation_context(conversation_id, user)
            if conversation_history is None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )
        else:
            conversation = create_conversation("New Chat", user)
            conversation_id = conversation.get(
                "session_id", str(conversation["_id"])
            )

        if use_documents and is_employee_count_question(question):
            authorized_documents = get_accessible_documents(document_ids, user)
            if authorized_documents is None:
                raise HTTPException(
                    status_code=404,
                    detail="A selected document was not found or is not accessible.",
                )
            result = aggregate_employee_records(question, authorized_documents)
        elif use_documents:
            result = generate_answer(
                question=question,
                document_ids=document_ids,
                top_k=8,
                conversation_history=conversation_history,
                thread_id=conversation_id,
            )
        else:
            result = generate_general_answer(
                question=question,
                conversation_history=conversation_history,
            )

        try:
            add_exchange(
                conversation_id=conversation_id,
                question=question,
                answer=result["answer"],
                user=user,
                sources=result.get("sources", []),
                graph_trace=result.get("graph_trace"),
            )
        except ValueError:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            ) from None

        return {
            **result,
            "conversation_id": conversation_id,
            "session_id": conversation_id,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Chat request failed (%s)", type(exc).__name__)

        raise HTTPException(
            status_code=500,
            detail="The assistant could not process the request.",
        )