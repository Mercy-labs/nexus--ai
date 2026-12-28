"""
NEXUS Structured Logging Engine.

Features:
- Structured JSON log records.
- Consistent timestamps and severity levels.
- Component and operation context.
- Task, agent and correlation identifiers.
- Exception serialisation.
- Secret and sensitive-field redaction.
- Console and rotating file handlers.
- Context-aware logging adapters.
- Runtime configuration.
- Standard-library compatibility.

Logs are diagnostic records, not a substitute for audit trails.
Security-sensitive actions require dedicated immutable auditing.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import re
import sys
import threading
import traceback
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


# ---------------------------------------------------------------------
# Context propagation
# ---------------------------------------------------------------------

_log_context: ContextVar[dict[str, Any]] = ContextVar(
    "nexus_log_context",
    default={},
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_log_context(**values: Any) -> None:
    """Add or replace values in the current execution context."""

    current = dict(_log_context.get())
    current.update(values)
    _log_context.set(current)


def clear_log_context() -> None:
    """Clear contextual values in the current execution context."""

    _log_context.set({})


def get_log_context() -> dict[str, Any]:
    return dict(_log_context.get())


class LogContext:
    """
    Temporarily apply contextual fields to log records.

    Context is restored when the block exits.
    """

    def __init__(self, **values: Any) -> None:
        self.values = values
        self.token = None

    def __enter__(self) -> "LogContext":
        current = dict(_log_context.get())
        current.update(self.values)

        self.token = _log_context.set(current)

        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        exc_traceback: Any,
    ) -> None:
        if self.token is not None:
            _log_context.reset(self.token)


# ---------------------------------------------------------------------
# Sensitive data protection
# ---------------------------------------------------------------------

class SensitiveDataRedactor:
    """
    Redacts common secret-bearing fields and credential patterns.

    This is defence in depth, not a guarantee that arbitrary secrets
    can be detected. Applications should avoid logging secrets at
    the source.
    """

    REDACTED = "[REDACTED]"

    SENSITIVE_KEYS = {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "authorization",
        "access_token",
        "refresh_token",
        "private_key",
        "client_secret",
        "credential",
        "credentials",
        "cookie",
        "set_cookie",
    }

    PATTERNS = [
        re.compile(
            r"(?i)(api[_-]?key|access[_-]?token|"
            r"refresh[_-]?token|client[_-]?secret)"
            r"(\s*[:=]\s*)([^\s,;]+)"
        ),
        re.compile(
            r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"
        ),
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
            r".*?"
            r"-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ]

    def redact_text(self, value: str) -> str:
        result = value

        for pattern in self.PATTERNS:
            if pattern.groups >= 3:
                result = pattern.sub(
                    lambda match: (
                        match.group(1)
                        + match.group(2)
                        + self.REDACTED
                    ),
                    result,
                )
            elif pattern.groups >= 1:
                result = pattern.sub(
                    lambda match: (
                        match.group(1)
                        + self.REDACTED
                    ),
                    result,
                )
            else:
                result = pattern.sub(
                    self.REDACTED,
                    result,
                )

        return result

    def redact(
        self,
        value: Any,
        *,
        key: str | None = None,
        depth: int = 0,
    ) -> Any:
        if key is not None:
            normalised = key.lower().replace("-", "_")

            if normalised in self.SENSITIVE_KEYS:
                return self.REDACTED

            if any(
                sensitive in normalised
                for sensitive in (
                    "password",
                    "secret",
                    "api_key",
                    "token",
                    "credential",
                    "private_key",
                )
            ):
                return self.REDACTED

        if depth > 12:
            return "[MAX_DEPTH_REACHED]"

        if isinstance(value, str):
            return self.redact_text(value)

        if isinstance(value, Mapping):
            return {
                str(item_key): self.redact(
                    item_value,
                    key=str(item_key),
                    depth=depth + 1,
                )
                for item_key, item_value in value.items()
            }

        if isinstance(value, (list, tuple, set)):
            return [
                self.redact(
                    item,
                    depth=depth + 1,
                )
                for item in value
            ]

        if isinstance(value, (int, float, bool)) or value is None:
            return value

        return str(value)


# ---------------------------------------------------------------------
# Structured record construction
# ---------------------------------------------------------------------

class NexusLogRecord:
    """Normalised representation of one logging event."""

    def __init__(
        self,
        *,
        level: str,
        message: str,
        logger_name: str,
        component: str | None = None,
        operation: str | None = None,
        task_id: str | None = None,
        agent_id: str | None = None,
        correlation_id: str | None = None,
        fields: Mapping[str, Any] | None = None,
        exception: str | None = None,
    ) -> None:
        self.timestamp = utc_timestamp()
        self.level = level
        self.message = message
        self.logger_name = logger_name

        self.context = {
            **get_log_context(),
            "component": component,
            "operation": operation,
            "task_id": task_id,
            "agent_id": agent_id,
            "correlation_id": correlation_id,
        }

        self.context = {
            key: value
            for key, value in self.context.items()
            if value is not None
        }

        self.fields = dict(fields or {})
        self.exception = exception

    def to_dict(
        self,
        redactor: SensitiveDataRedactor,
    ) -> dict[str, Any]:
        record = {
            "timestamp": self.timestamp,
            "level": self.level,
            "logger": self.logger_name,
            "message": self.message,
            "context": self.context,
            "fields": self.fields,
        }

        if self.exception is not None:
            record["exception"] = self.exception

        return redactor.redact(record)


# ---------------------------------------------------------------------
# JSON formatter
# ---------------------------------------------------------------------

class NexusJSONFormatter(logging.Formatter):
    """Convert Python log records into structured JSON."""

    def __init__(
        self,
        *,
        redact_sensitive_data: bool = True,
    ) -> None:
        super().__init__()

        self.redactor = SensitiveDataRedactor()
        self.redact_enabled = redact_sensitive_data

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()

        exception = None

        if record.exc_info:
            exception = "".join(
                traceback.format_exception(*record.exc_info)
            )

        fields = getattr(
            record,
            "nexus_fields",
            {},
        )

        context = getattr(
            record,
            "nexus_context",
            {},
        )

        structured = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
            "context": {
                **get_log_context(),
                **context,
            },
            "fields": fields,
        }

        if exception:
            structured["exception"] = exception

        if self.redact_enabled:
            structured = self.redactor.redact(structured)

        return json.dumps(
            structured,
            ensure_ascii=False,
            default=str,
            separators=(",", ":"),
        )


# ---------------------------------------------------------------------
# Context-aware logger
# ---------------------------------------------------------------------

class NexusLogger:
    """
    Application-facing logging interface.

    Supports structured fields without requiring every subsystem
    to construct JSON or manipulate Python LogRecord objects.
    """

    def __init__(
        self,
        name: str,
        logger: logging.Logger | None = None,
    ) -> None:
        self.name = name
        self._logger = logger or logging.getLogger(name)

    def _log(
        self,
        level: int,
        message: str,
        *,
        component: str | None = None,
        operation: str | None = None,
        task_id: str | None = None,
        agent_id: str | None = None,
        correlation_id: str | None = None,
        fields: Mapping[str, Any] | None = None,
        exc_info: Any = None,
    ) -> None:
        context = {
            "component": component,
            "operation": operation,
            "task_id": task_id,
            "agent_id": agent_id,
            "correlation_id": correlation_id,
        }

        context = {
            key: value
            for key, value in context.items()
            if value is not None
        }

        self._logger.log(
            level,
            message,
            extra={
                "nexus_context": context,
                "nexus_fields": dict(fields or {}),
            },
            exc_info=exc_info,
            stacklevel=3,
        )

    def debug(self, message: str, **kwargs: Any) -> None:
        self._log(logging.DEBUG, message, **kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        self._log(logging.INFO, message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        self._log(logging.WARNING, message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        self._log(logging.ERROR, message, **kwargs)

    def critical(self, message: str, **kwargs: Any) -> None:
        self._log(logging.CRITICAL, message, **kwargs)

    def exception(self, message: str, **kwargs: Any) -> None:
        self._log(
            logging.ERROR,
            message,
            exc_info=True,
            **kwargs,
        )


# ---------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------

_configuration_lock = threading.RLock()
_configured_loggers: set[str] = set()


def configure_logging(
    *,
    level: str | int = "INFO",
    json_output: bool = True,
    log_file: str | Path | None = None,
    max_file_bytes: int = 20_000_000,
    backup_count: int = 5,
    redact_sensitive_data: bool = True,
    stream: Any = None,
) -> None:
    """
    Configure the NEXUS root logger.

    Existing handlers are replaced to avoid duplicate records when
    configuration is applied repeatedly.
    """

    with _configuration_lock:
        root = logging.getLogger("nexus")

        numeric_level = (
            level
            if isinstance(level, int)
            else logging.getLevelName(level.upper())
        )

        if not isinstance(numeric_level, int):
            raise ValueError(f"Invalid logging level: {level}")

        root.setLevel(numeric_level)

        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()

        formatter: logging.Formatter

        if json_output:
            formatter = NexusJSONFormatter(
                redact_sensitive_data=redact_sensitive_data,
            )
        else:
            formatter = logging.Formatter(
                "%(asctime)s %(levelname)s "
                "%(name)s: %(message)s"
            )

        console_handler = logging.StreamHandler(
            stream or sys.stderr
        )

        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)

        root.addHandler(console_handler)

        if log_file is not None:
            path = Path(log_file)
            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            file_handler = logging.handlers.RotatingFileHandler(
                path,
                maxBytes=max_file_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )

            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)

            root.addHandler(file_handler)

        root.propagate = False


# ---------------------------------------------------------------------
# Logger factory
# ---------------------------------------------------------------------

def get_logger(name: str) -> NexusLogger:
    """Create a logger under the NEXUS namespace."""

    if not name.strip():
        raise ValueError("Logger name cannot be empty")

    if name == "nexus":
        full_name = name
    elif name.startswith("nexus."):
        full_name = name
    else:
        full_name = f"nexus.{name}"

    return NexusLogger(
        name=full_name,
        logger=logging.getLogger(full_name),
    )


# ---------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------

def shutdown_logging() -> None:
    """Flush and close NEXUS logging handlers."""

    with _configuration_lock:
        root = logging.getLogger("nexus")

        for handler in root.handlers[:]:
            handler.flush()
            handler.close()
            root.removeHandler(handler)


__all__ = [
    "set_log_context",
    "clear_log_context",
    "get_log_context",
    "LogContext",
    "SensitiveDataRedactor",
    "NexusLogRecord",
    "NexusJSONFormatter",
    "NexusLogger",
    "configure_logging",
    "get_logger",
    "shutdown_logging",
]