"""
Standardized logging utilities for ApexGrid Motorsport Intelligence Platform.
"""

import contextlib
import contextvars
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, Optional

_CLI_LOG_EMITTER: Optional[Callable[[str], None]] = None
_LOG_CONTEXT: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar("apexgrid_log_ctx", default=None)


@contextlib.contextmanager
def bind_log_context(**fields: Any) -> Iterator[None]:
    """Bind structured correlation fields (e.g. request_id, job_id) to the current async/thread context."""
    current = dict(_LOG_CONTEXT.get() or {})
    current.update({k: v for k, v in fields.items() if v is not None})
    token = _LOG_CONTEXT.set(current)
    try:
        yield
    finally:
        _LOG_CONTEXT.reset(token)


class JsonLogFormatter(logging.Formatter):
    """Structured JSON log formatter with bound correlation context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        ctx = _LOG_CONTEXT.get()
        if ctx:
            payload.update(ctx)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def register_cli_log_emitter(emitter: Optional[Callable[[str], None]]) -> None:
    """Allow interactive CLI entrypoints to attach a Rich-aware log emitter without utils->cli imports."""
    global _CLI_LOG_EMITTER
    _CLI_LOG_EMITTER = emitter


class SynchronizedConsoleHandler(logging.Handler):
    """
    Logging handler that writes to stderr by default and delegates to an
    optional registered CLI emitter (e.g. Rich Console) when active.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if _CLI_LOG_EMITTER is not None and os.environ.get("APEXGRID_LOG_FORMAT", "").lower() != "json":
                _CLI_LOG_EMITTER(msg)
            else:
                sys.stderr.write(msg + "\n")
                sys.stderr.flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


_SHARED_HANDLER: Optional[SynchronizedConsoleHandler] = None


def get_console_handler() -> SynchronizedConsoleHandler:
    """Returns the shared synchronized console logging handler singleton."""
    global _SHARED_HANDLER
    if _SHARED_HANDLER is None:
        _SHARED_HANDLER = SynchronizedConsoleHandler()
        if os.environ.get("APEXGRID_LOG_FORMAT", "").lower() == "json":
            _SHARED_HANDLER.setFormatter(JsonLogFormatter())
        else:
            _SHARED_HANDLER.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
            )
    return _SHARED_HANDLER


def get_logger(name: str = "f1_predictor") -> logging.Logger:
    """
    Returns a configured logger with the synchronized console handler.
    Guarantees no duplicate handlers are attached on repeated calls.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.addHandler(get_console_handler())
    return logger
