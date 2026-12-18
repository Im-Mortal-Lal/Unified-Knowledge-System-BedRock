import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADMIN = ROOT / "admin"
if str(ADMIN) not in sys.path:
    sys.path.insert(0, str(ADMIN))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep existing S3-mocked unit tests on the S3 code path. New API tests opt
# into local storage themselves.
os.environ.setdefault("EMBEDDING_BACKEND", "local")
os.environ.setdefault("LLM_BACKEND", "extractive")
os.environ.setdefault("GRADE_BACKEND", "lexical")
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("FAISS_INDEX_DIR", str(ROOT / "data" / "pytest_faiss"))
os.environ.setdefault("LOCAL_STORAGE_DIR", str(ROOT / "data" / "pytest_storage"))
os.environ.setdefault("PRIVACY_REDACTION_ENABLED", "true")
