import json
import os
import re
from functools import lru_cache


_RULES = (
    ("email", re.compile(r"(?i)(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    (
        "phone",
        re.compile(
            r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
        ),
    ),
    (
        "credential",
        re.compile(
            r"(?i)\b(password|passwd|pwd|api[_ -]?key|access[_ -]?token|"
            r"secret|client[_ -]?secret)\b(\s*[:=]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
        ),
    ),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    (
        "api_key",
        re.compile(
            r"\b(?:AKIA[0-9A-Z]{16}|(?:sk|ghp|gho|ghu|ghs|ghr|xox[baprs])-"
            r"[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{30,})\b"
        ),
    ),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    (
        "city",
        re.compile(
            r"(?i)(?P<prefix>\bcity(?:[_ -]?name)?\b[\"']?\s*[:=]\s*)"
            r"(?P<value>\"[^\"\r\n]*\"|'[^'\r\n]*'|[^,;\r\n]+)"
        ),
    ),
    (
        "address",
        re.compile(
            r"(?i)(?P<prefix>\baddress\b[\"']?\s*[:=]\s*)"
            r"(?P<value>\"[^\"\r\n]*\"|'[^'\r\n]*'|[^;\r\n]+)"
        ),
    ),
)


@lru_cache(maxsize=8)
def _custom_rules(configured_patterns):
    if not configured_patterns:
        return ()

    try:
        patterns = json.loads(configured_patterns)
        if not isinstance(patterns, list) or any(
            not isinstance(pattern, str) or len(pattern) > 500
            for pattern in patterns
        ):
            raise ValueError
        return tuple(
            ("custom", re.compile(pattern)) for pattern in patterns
        )
    except (json.JSONDecodeError, re.error, ValueError) as exc:
        raise RuntimeError("PRIVACY_CUSTOM_PATTERNS must be a JSON array of valid regular expressions") from exc


def _rules():
    return _RULES + _custom_rules(os.getenv("PRIVACY_CUSTOM_PATTERNS", ""))


def detect_sensitive_data(text):
    """Return detector labels only; detected values are never returned."""
    if not isinstance(text, str):
        return []
    return [
        label
        for label, pattern in _rules()
        if pattern.search(text)
    ]


def _redact_field(match, label):
    value = match.group("value")
    if value[:1] in {"\"", "'"} and value[-1:] == value[:1]:
        replacement = f"{value[:1]}[REDACTED_{label.upper()}]{value[:1]}"
    else:
        replacement = f"[REDACTED_{label.upper()}]{value[len(value.rstrip()):]}"
    return f"{match.group('prefix')}{replacement}"


def redact_sensitive_data(text):
    """Mask common sensitive values without changing ordinary question text."""
    if not isinstance(text, str):
        return text
    if os.getenv("PRIVACY_REDACTION_ENABLED", "true").lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return text

    redacted = text
    for label, pattern in _rules():
        if label == "credential":
            redacted = pattern.sub(
                lambda match: (
                    f"{match.group(1)}{match.group(2)}[REDACTED_CREDENTIAL]"
                ),
                redacted,
            )
        elif label == "bearer_token":
            redacted = pattern.sub("Bearer [REDACTED_TOKEN]", redacted)
        elif label in {"city", "address"}:
            redacted = pattern.sub(
                lambda match: _redact_field(match, label),
                redacted,
            )
        else:
            redacted = pattern.sub(f"[REDACTED_{label.upper()}]", redacted)
    return redacted
