"""Structured logging.

Modules log through ``logging.getLogger(__name__)`` and pass context as
``extra={"ctx": {...}}``. :func:`configure_logging` installs a formatter that
renders that context as ``key=value`` pairs (default) or one JSON object per
line (``json=True``), so logs are both readable and machine-parsable.
"""

from __future__ import annotations

import json as _json
import logging
import sys
from datetime import UTC, datetime
from typing import Any


class StructuredFormatter(logging.Formatter):
    def __init__(self, as_json: bool = False) -> None:
        super().__init__()
        self.as_json = as_json

    def format(self, record: logging.LogRecord) -> str:
        ctx: dict[str, Any] = getattr(record, "ctx", {}) or {}
        if self.as_json:
            payload = {
                "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
                "level": record.levelname,
                "logger": record.name,
                "msg": record.getMessage(),
                **ctx,
            }
            if record.exc_info:
                payload["exc"] = self.formatException(record.exc_info)
            return _json.dumps(payload, default=str)
        kv = " ".join(f"{k}={v}" for k, v in ctx.items())
        line = f"{record.levelname:<7} {record.name}: {record.getMessage()}" + (f" | {kv}" if kv else "")
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def configure_logging(level: str = "WARNING", as_json: bool = False) -> None:
    """Configure the ``monea`` logger hierarchy (stderr). Safe to call repeatedly."""
    logger = logging.getLogger("monea")
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(StructuredFormatter(as_json))
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
