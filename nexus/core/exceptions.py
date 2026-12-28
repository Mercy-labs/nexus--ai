"""
NEXUS Core Exception and Recovery Framework.

Provides:
- Structured exception hierarchy.
- Machine-readable error codes.
- Failure severity and recovery classifications.
- Retry eligibility and retry-delay calculation.
- Safe diagnostic metadata.
- Exception chaining and conversion.
- Consistent error reporting across NEXUS subsystems.

This module deliberately has no dependency on higher-level NEXUS
components, preventing circular imports throughout the platform.
"""

from __future__ import annotations

import random
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4


# ---------------------------------------------------------------------
# Time utilities
# ---------------------------------------------------------------------

def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------

class ErrorSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"
    FATAL = "fatal"


class RecoveryStrategy(str, Enum):
    NONE = "none"
    RETRY = "retry"
    RETRY_WITH_BACKOFF = "retry_with_backoff"
    RESTART_COMPONENT = "restart_component"
    REPLAN = "replan"
    FALLBACK = "fallback"
    HUMAN_REVIEW = "human_review"
    ABORT = "abort"


class ErrorCategory(str, Enum):
    CONFIGURATION = "configuration"
    VALIDATION = "validation"
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    NETWORK = "network"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    RESOURCE = "resource"
    STORAGE = "storage"
    MODEL = "model"
    INFERENCE = "inference"
    TRAINING = "training"
    AGENT = "agent"
    ORCHESTRATION = "orchestration"
    EXECUTION = "execution"
    SANDBOX = "sandbox"
    RESEARCH = "research"
    VERIFICATION = "verification"
    SECURITY = "security"
    INTERNAL = "internal"


# ---------------------------------------------------------------------
# Structured error information
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ErrorContext:
    """
    Context attached to an error.

    Sensitive credentials and secrets must never be placed in metadata.
    """

    component: str
    operation: str | None = None
    task_id: str | None = None
    agent_id: str | None = None
    correlation_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "operation": self.operation,
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "correlation_id": self.correlation_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class ErrorReport:
    """Serializable representation of a NEXUS failure."""

    error_id: str
    error_code: str
    category: ErrorCategory
    severity: ErrorSeverity
    recovery: RecoveryStrategy
    message: str
    timestamp: datetime
    context: ErrorContext
    retryable: bool
    retry_after_seconds: float | None = None
    exception_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_id": self.error_id,
            "error_code": self.error_code,
            "category": self.category.value,
            "severity": self.severity.value,
            "recovery": self.recovery.value,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "context": self.context.to_dict(),
            "retryable": self.retryable,
            "retry_after_seconds": self.retry_after_seconds,
            "exception_type": self.exception_type,
        }


# ---------------------------------------------------------------------
# Base exception
# ---------------------------------------------------------------------

class NexusError(Exception):
    """
    Base class for all controlled NEXUS application failures.

    Subsystems should raise specific subclasses rather than generic
    exceptions whenever the failure can be classified.
    """

    default_code = "NEXUS-0000"
    default_category = ErrorCategory.INTERNAL
    default_severity = ErrorSeverity.ERROR
    default_recovery = RecoveryStrategy.NONE
    default_retryable = False

    def __init__(
        self,
        message: str,
        *,
        context: ErrorContext | None = None,
        cause: BaseException | None = None,
        metadata: Mapping[str, Any] | None = None,
        error_id: str | None = None,
    ) -> None:
        super().__init__(message)

        self.message = message
        self.context = context or ErrorContext(
            component="unknown",
            metadata=metadata or {},
        )
        self.cause = cause
        self.error_id = error_id or str(uuid4())
        self.timestamp = utc_now()

    @property
    def code(self) -> str:
        return self.default_code

    @property
    def category(self) -> ErrorCategory:
        return self.default_category

    @property
    def severity(self) -> ErrorSeverity:
        return self.default_severity

    @property
    def recovery(self) -> RecoveryStrategy:
        return self.default_recovery

    @property
    def retryable(self) -> bool:
        return self.default_retryable

    def to_report(
        self,
        retry_after_seconds: float | None = None,
    ) -> ErrorReport:
        return ErrorReport(
            error_id=self.error_id,
            error_code=self.code,
            category=self.category,
            severity=self.severity,
            recovery=self.recovery,
            message=self.message,
            timestamp=self.timestamp,
            context=self.context,
            retryable=self.retryable,
            retry_after_seconds=retry_after_seconds,
            exception_type=type(self).__name__,
        )

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


# ---------------------------------------------------------------------
# Configuration and validation
# ---------------------------------------------------------------------

class ConfigurationError(NexusError):
    default_code = "NEXUS-1001"
    default_category = ErrorCategory.CONFIGURATION
    default_recovery = RecoveryStrategy.HUMAN_REVIEW


class ContractValidationError(NexusError):
    default_code = "NEXUS-1002"
    default_category = ErrorCategory.VALIDATION
    default_recovery = RecoveryStrategy.REPLAN


class InvalidStateError(NexusError):
    default_code = "NEXUS-1003"
    default_category = ErrorCategory.VALIDATION
    default_recovery = RecoveryStrategy.REPLAN


# ---------------------------------------------------------------------
# Connectivity and external services
# ---------------------------------------------------------------------

class NetworkError(NexusError):
    default_code = "NEXUS-2001"
    default_category = ErrorCategory.NETWORK
    default_recovery = RecoveryStrategy.RETRY_WITH_BACKOFF
    default_retryable = True


class ConnectionTimeoutError(NetworkError):
    default_code = "NEXUS-2002"
    default_category = ErrorCategory.TIMEOUT


class RateLimitError(NexusError):
    default_code = "NEXUS-2003"
    default_category = ErrorCategory.RATE_LIMIT
    default_recovery = RecoveryStrategy.RETRY_WITH_BACKOFF
    default_retryable = True


class ExternalServiceError(NexusError):
    default_code = "NEXUS-2004"
    default_category = ErrorCategory.NETWORK
    default_recovery = RecoveryStrategy.FALLBACK
    default_retryable = True


# ---------------------------------------------------------------------
# Security and access control
# ---------------------------------------------------------------------

class AuthenticationError(NexusError):
    default_code = "NEXUS-3001"
    default_category = ErrorCategory.AUTHENTICATION
    default_severity = ErrorSeverity.WARNING
    default_recovery = RecoveryStrategy.HUMAN_REVIEW


class AuthorizationError(NexusError):
    default_code = "NEXUS-3002"
    default_category = ErrorCategory.AUTHORIZATION
    default_severity = ErrorSeverity.WARNING
    default_recovery = RecoveryStrategy.ABORT


class SecurityViolationError(NexusError):
    default_code = "NEXUS-3003"
    default_category = ErrorCategory.SECURITY
    default_severity = ErrorSeverity.CRITICAL
    default_recovery = RecoveryStrategy.ABORT


class UnsafeOperationError(SecurityViolationError):
    default_code = "NEXUS-3004"


# ---------------------------------------------------------------------
# Compute and resource management
# ---------------------------------------------------------------------

class ResourceExhaustionError(NexusError):
    default_code = "NEXUS-4001"
    default_category = ErrorCategory.RESOURCE
    default_severity = ErrorSeverity.ERROR
    default_recovery = RecoveryStrategy.REPLAN
    default_retryable = True


class MemoryLimitError(ResourceExhaustionError):
    default_code = "NEXUS-4002"


class ComputeLimitError(ResourceExhaustionError):
    default_code = "NEXUS-4003"


class StorageError(NexusError):
    default_code = "NEXUS-4004"
    default_category = ErrorCategory.STORAGE
    default_recovery = RecoveryStrategy.FALLBACK


# ---------------------------------------------------------------------
# Intelligence and model execution
# ---------------------------------------------------------------------

class ModelError(NexusError):
    default_code = "NEXUS-5001"
    default_category = ErrorCategory.MODEL
    default_recovery = RecoveryStrategy.FALLBACK


class ModelUnavailableError(ModelError):
    default_code = "NEXUS-5002"
    default_retryable = True
    default_recovery = RecoveryStrategy.RETRY_WITH_BACKOFF


class InferenceError(ModelError):
    default_code = "NEXUS-5003"
    default_category = ErrorCategory.INFERENCE
    default_recovery = RecoveryStrategy.FALLBACK


class TrainingError(NexusError):
    default_code = "NEXUS-5004"
    default_category = ErrorCategory.TRAINING
    default_recovery = RecoveryStrategy.RESTART_COMPONENT


# ---------------------------------------------------------------------
# Agents and orchestration
# ---------------------------------------------------------------------

class AgentError(NexusError):
    default_code = "NEXUS-6001"
    default_category = ErrorCategory.AGENT
    default_recovery = RecoveryStrategy.REPLAN


class AgentUnavailableError(AgentError):
    default_code = "NEXUS-6002"
    default_retryable = True
    default_recovery = RecoveryStrategy.RETRY_WITH_BACKOFF


class OrchestrationError(NexusError):
    default_code = "NEXUS-6003"
    default_category = ErrorCategory.ORCHESTRATION
    default_recovery = RecoveryStrategy.REPLAN


class DependencyResolutionError(OrchestrationError):
    default_code = "NEXUS-6004"


class ExecutionError(NexusError):
    default_code = "NEXUS-6005"
    default_category = ErrorCategory.EXECUTION
    default_recovery = RecoveryStrategy.FALLBACK


class SandboxViolationError(NexusError):
    default_code = "NEXUS-6006"
    default_category = ErrorCategory.SANDBOX
    default_severity = ErrorSeverity.CRITICAL
    default_recovery = RecoveryStrategy.ABORT


# ---------------------------------------------------------------------
# Research and verification
# ---------------------------------------------------------------------

class ResearchError(NexusError):
    default_code = "NEXUS-7001"
    default_category = ErrorCategory.RESEARCH
    default_recovery = RecoveryStrategy.REPLAN


class ExperimentError(ResearchError):
    default_code = "NEXUS-7002"


class VerificationError(NexusError):
    default_code = "NEXUS-7003"
    default_category = ErrorCategory.VERIFICATION
    default_recovery = RecoveryStrategy.REPLAN


class EvidenceIntegrityError(VerificationError):
    default_code = "NEXUS-7004"
    default_severity = ErrorSeverity.CRITICAL
    default_recovery = RecoveryStrategy.HUMAN_REVIEW


# ---------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded exponential-backoff policy."""

    max_attempts: int = 4
    initial_delay_seconds: float = 1.0
    maximum_delay_seconds: float = 60.0
    multiplier: float = 2.0
    jitter: float = 0.2

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        if self.initial_delay_seconds < 0:
            raise ValueError("initial_delay_seconds cannot be negative")

        if self.maximum_delay_seconds < 0:
            raise ValueError("maximum_delay_seconds cannot be negative")

        if self.multiplier < 1:
            raise ValueError("multiplier must be at least 1")

        if not 0 <= self.jitter <= 1:
            raise ValueError("jitter must be between 0 and 1")

    def delay_for_attempt(self, attempt: int) -> float:
        """
        Calculate the delay before the next attempt.

        Attempt numbering begins at 1.
        """
        if attempt < 1:
            raise ValueError("attempt must be at least 1")

        base = self.initial_delay_seconds * (
            self.multiplier ** (attempt - 1)
        )

        bounded = min(base, self.maximum_delay_seconds)

        variation = random.uniform(
            1.0 - self.jitter,
            1.0 + self.jitter,
        )

        return max(0.0, bounded * variation)

    def permits_retry(self, completed_attempts: int) -> bool:
        return (
            0 <= completed_attempts < self.max_attempts
        )


# ---------------------------------------------------------------------
# Error conversion and diagnostics
# ---------------------------------------------------------------------

def normalize_exception(
    error: BaseException,
    *,
    component: str,
    operation: str | None = None,
    task_id: str | None = None,
    agent_id: str | None = None,
    correlation_id: str | None = None,
) -> NexusError:
    """
    Convert an unknown exception into a structured NEXUS error.

    Existing NexusError instances retain their original identity.
    """

    if isinstance(error, NexusError):
        return error

    context = ErrorContext(
        component=component,
        operation=operation,
        task_id=task_id,
        agent_id=agent_id,
        correlation_id=correlation_id,
        metadata={
            "original_exception": type(error).__name__,
        },
    )

    return NexusError(
        message=str(error) or "An unexpected failure occurred",
        context=context,
        cause=error,
    )


def build_error_report(
    error: BaseException,
    *,
    component: str,
    operation: str | None = None,
    task_id: str | None = None,
    agent_id: str | None = None,
    correlation_id: str | None = None,
    retry_after_seconds: float | None = None,
) -> ErrorReport:
    """Create a standard error report from any exception."""

    normalized = normalize_exception(
        error,
        component=component,
        operation=operation,
        task_id=task_id,
        agent_id=agent_id,
        correlation_id=correlation_id,
    )

    return normalized.to_report(
        retry_after_seconds=retry_after_seconds,
    )


def format_exception_trace(
    error: BaseException,
) -> str:
    """
    Format diagnostic traceback text.

    Tracebacks may contain sensitive values. Do not expose them
    to untrusted users or external agents.
    """

    return "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )


__all__ = [
    "ErrorSeverity",
    "RecoveryStrategy",
    "ErrorCategory",
    "ErrorContext",
    "ErrorReport",
    "NexusError",
    "ConfigurationError",
    "ContractValidationError",
    "InvalidStateError",
    "NetworkError",
    "ConnectionTimeoutError",
    "RateLimitError",
    "ExternalServiceError",
    "AuthenticationError",
    "AuthorizationError",
    "SecurityViolationError",
    "UnsafeOperationError",
    "ResourceExhaustionError",
    "MemoryLimitError",
    "ComputeLimitError",
    "StorageError",
    "ModelError",
    "ModelUnavailableError",
    "InferenceError",
    "TrainingError",
    "AgentError",
    "AgentUnavailableError",
    "OrchestrationError",
    "DependencyResolutionError",
    "ExecutionError",
    "SandboxViolationError",
    "ResearchError",
    "ExperimentError",
    "VerificationError",
    "EvidenceIntegrityError",
    "RetryPolicy",
    "normalize_exception",
    "build_error_report",
    "format_exception_trace",
]