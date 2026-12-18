"""LangGraph checkpointers keyed by conversation thread_id.

MongoDB Atlas still stores the user-visible conversation. The checkpointer is a
separate LangGraph memory of node state so a thread can be inspected or resumed.
MemorySaver is the default; SQLite is used when LANGGRAPH_CHECKPOINT=sqlite.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver


_checkpointer = None
_sqlite_conn = None


def get_checkpointer():
    global _checkpointer, _sqlite_conn
    if _checkpointer is not None:
        return _checkpointer

    backend = os.getenv("LANGGRAPH_CHECKPOINT", "memory").strip().lower()
    if backend == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = Path(os.getenv("LANGGRAPH_SQLITE_PATH", "data/langgraph_checkpoints.sqlite"))
        path.parent.mkdir(parents=True, exist_ok=True)
        _sqlite_conn = sqlite3.connect(str(path), check_same_thread=False)
        saver = SqliteSaver(_sqlite_conn)
        saver.setup()
        _checkpointer = saver
        return _checkpointer

    _checkpointer = MemorySaver()
    return _checkpointer


def reset_checkpointer() -> None:
    """Drop the process checkpointer. Tests use this between cases."""
    global _checkpointer, _sqlite_conn
    _checkpointer = None
    if _sqlite_conn is not None:
        _sqlite_conn.close()
        _sqlite_conn = None
