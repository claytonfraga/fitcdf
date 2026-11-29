"""Persistent JSONL audit trail emitted exclusively by the coordinator process."""

import json
import logging
import os
import platform
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["ExecutionAudit"]


class _AuditFileHandler(logging.FileHandler):
    def handleError(self, record: logging.LogRecord) -> None:
        # Persistence failures must never degrade into silent success.
        raise OSError("Failed to persist audit log.")


class ExecutionAudit:
    """Coordinator-owned JSONL audit logger with correlation IDs and monotonic timing."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.execution_id = uuid.uuid4().hex
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        self.path = Path(path or Path("logs") / f"{timestamp}-{self.execution_id}.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.started_monotonic = time.monotonic()
        self.handler = _AuditFileHandler(self.path, encoding="utf-8", mode="a")
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger = logging.Logger(
            f"distribution_lab.audit.{self.execution_id}",
            logging.INFO,
        )
        self.logger.addHandler(self.handler)
        self.closed = False
        self.record("execution_start", pid=os.getpid(), python=platform.python_version())

    def record(self, event: str, **data: Any) -> None:
        """Append a structured JSONL event entry."""
        entry = {
            **data,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "monotonic_seconds": time.monotonic() - self.started_monotonic,
            "level": "WARNING" if event == "timeout" else "INFO",
            "execution_id": self.execution_id,
            "event": event,
        }
        self.logger.log(
            logging.WARNING if event == "timeout" else logging.INFO,
            json.dumps(entry, ensure_ascii=False, allow_nan=False),
        )

    def close(self) -> None:
        """Detach and close the underlying audit file handler."""
        if not self.closed:
            self.logger.removeHandler(self.handler)
            self.handler.close()
            self.closed = True

    def __enter__(self) -> "ExecutionAudit":
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        self.close()
