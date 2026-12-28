"""
NEXUS Execution Context.

Provides:
- Unique execution and correlation identifiers.
- Parent-child execution relationships.
- Deadlines and timeout enforcement.
- Cooperative cancellation.
- Resource budgets.
- Execution metadata.
- Context propagation through asynchronous tasks.
- Lifecycle state transitions.
- Structured execution snapshots.

An execution context is the shared operational boundary for a
task, agent, model call, experiment or research workflow.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4


# ---------------------------------------------------------------------
# Time utilities
# ---------------------------------------------------------------------

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------
# Execution state
# ---------------------------------------------------------------------

class ExecutionState(str, Enum):
    CREATED = "created"
    INITIALISING = "initialising"
    RUNNING = "running"
    PAUSED = "paused"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


TERMINAL_STATES = {
    ExecutionState.COMPLETED,
    ExecutionState.FAILED,
    ExecutionState.CANCELLED,
    ExecutionState.TIMED_OUT,
}


ALLOWED_TRANSITIONS: dict[
    ExecutionState,
    set[ExecutionState],
] = {
    ExecutionState.CREATED: {
        ExecutionState.INITIALISING,
        ExecutionState.CANCELLED,
    },
    ExecutionState.INITIALISING: {
        ExecutionState.RUNNING,
        ExecutionState.FAILED,
        ExecutionState.CANCELLING,
    },
    ExecutionState.RUNNING: {
        ExecutionState.PAUSED,
        ExecutionState.CANCELLING,
        ExecutionState.COMPLETED,
        ExecutionState.FAILED,
        ExecutionState.TIMED_OUT,
    },
    ExecutionState.PAUSED: {
        ExecutionState.RUNNING,
        ExecutionState.CANCELLING,
        ExecutionState.FAILED,
    },
    ExecutionState.CANCELLING: {
        ExecutionState.CANCELLED,
        ExecutionState.FAILED,
    },
    ExecutionState.COMPLETED: set(),
    ExecutionState.FAILED: set(),
    ExecutionState.CANCELLED: set(),
    ExecutionState.TIMED_OUT: set(),
}


class ExecutionTransitionError(RuntimeError):
    pass


class ExecutionCancelledError(RuntimeError):
    pass


class ExecutionDeadlineExceeded(TimeoutError):
    pass


class ResourceBudgetExceeded(RuntimeError):
    pass


# ---------------------------------------------------------------------
# Resource budgets
# ---------------------------------------------------------------------

@dataclass(slots=True)
class ResourceBudget:
    """
    Limits for one execution.

    Consumption is tracked locally. Distributed accounting and
    hardware-enforced limits belong to the runtime scheduler.
    """

    max_tokens: int | None = None
    max_model_calls: int | None = None
    max_tool_calls: int | None = None
    max_network_requests: int | None = None
    max_compute_seconds: float | None = None

    tokens_used: int = 0
    model_calls_used: int = 0
    tool_calls_used: int = 0
    network_requests_used: int = 0
    compute_seconds_used: float = 0.0

    _lock: threading.RLock = field(
        default_factory=threading.RLock,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        limits = {
            "max_tokens": self.max_tokens,
            "max_model_calls": self.max_model_calls,
            "max_tool_calls": self.max_tool_calls,
            "max_network_requests": self.max_network_requests,
            "max_compute_seconds": self.max_compute_seconds,
        }

        for name, value in limits.items():
            if value is not None and value < 0:
                raise ValueError(
                    f"{name} cannot be negative"
                )

    def _consume(
        self,
        field_name: str,
        amount: int | float,
        maximum: int | float | None,
    ) -> None:
        if amount < 0:
            raise ValueError("Consumption cannot be negative")

        with self._lock:
            current = getattr(self, field_name)
            updated = current + amount

            if maximum is not None and updated > maximum:
                raise ResourceBudgetExceeded(
                    f"{field_name} budget exceeded: "
                    f"{updated} > {maximum}"
                )

            setattr(self, field_name, updated)

    def consume_tokens(self, amount: int) -> None:
        self._consume(
            "tokens_used",
            amount,
            self.max_tokens,
        )

    def consume_model_call(self, amount: int = 1) -> None:
        self._consume(
            "model_calls_used",
            amount,
            self.max_model_calls,
        )

    def consume_tool_call(self, amount: int = 1) -> None:
        self._consume(
            "tool_calls_used",
            amount,
            self.max_tool_calls,
        )

    def consume_network_request(self, amount: int = 1) -> None:
        self._consume(
            "network_requests_used",
            amount,
            self.max_network_requests,
        )

    def consume_compute_seconds(self, amount: float) -> None:
        self._consume(
            "compute_seconds_used",
            amount,
            self.max_compute_seconds,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_tokens": self.max_tokens,
                "tokens_used": self.tokens_used,
                "max_model_calls": self.max_model_calls,
                "model_calls_used": self.model_calls_used,
                "max_tool_calls": self.max_tool_calls,
                "tool_calls_used": self.tool_calls_used,
                "max_network_requests": self.max_network_requests,
                "network_requests_used": self.network_requests_used,
                "max_compute_seconds": self.max_compute_seconds,
                "compute_seconds_used": self.compute_seconds_used,
            }


# ---------------------------------------------------------------------
# Cancellation token
# ---------------------------------------------------------------------

class CancellationToken:
    """
    Cooperative cancellation signal.

    Components must explicitly check the token or await its event.
    It does not forcibly terminate arbitrary Python code.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reason: str | None = None
        self._requested_at: datetime | None = None

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def requested_at(self) -> datetime | None:
        return self._requested_at

    def cancel(
        self,
        reason: str = "Cancellation requested",
    ) -> bool:
        if self._event.is_set():
            return False

        self._reason = reason
        self._requested_at = utc_now()
        self._event.set()

        return True

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled:
            raise ExecutionCancelledError(
                self._reason or "Execution cancelled"
            )

    async def wait(self) -> None:
        await self._event.wait()


# ---------------------------------------------------------------------
# Execution context
# ---------------------------------------------------------------------

@dataclass(slots=True)
class ExecutionContext:
    """
    Shared state for one execution.

    Child contexts inherit correlation identity and receive their
    own cancellation token and resource budget unless explicitly
    configured otherwise.
    """

    execution_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    correlation_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    parent_execution_id: str | None = None

    task_id: str | None = None
    agent_id: str | None = None
    component: str = "nexus"

    created_at: datetime = field(default_factory=utc_now)

    deadline: datetime | None = None

    state: ExecutionState = ExecutionState.CREATED

    metadata: dict[str, Any] = field(default_factory=dict)

    resource_budget: ResourceBudget = field(
        default_factory=ResourceBudget
    )

    cancellation: CancellationToken = field(
        default_factory=CancellationToken
    )

    _started_monotonic: float | None = field(
        default=None,
        repr=False,
    )

    _completed_monotonic: float | None = field(
        default=None,
        repr=False,
    )

    _state_lock: threading.RLock = field(
        default_factory=threading.RLock,
        repr=False,
    )

    @classmethod
    def create(
        cls,
        *,
        task_id: str | None = None,
        agent_id: str | None = None,
        component: str = "nexus",
        timeout_seconds: float | None = None,
        resource_budget: ResourceBudget | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ExecutionContext":
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        deadline = None

        if timeout_seconds is not None:
            deadline = utc_now() + timedelta(
                seconds=timeout_seconds
            )

        return cls(
            task_id=task_id,
            agent_id=agent_id,
            component=component,
            deadline=deadline,
            resource_budget=resource_budget or ResourceBudget(),
            metadata=dict(metadata or {}),
        )

    # -----------------------------------------------------------------
    # Lifecycle transitions
    # -----------------------------------------------------------------

    def transition(self, target: ExecutionState) -> None:
        with self._state_lock:
            if target not in ALLOWED_TRANSITIONS[self.state]:
                raise ExecutionTransitionError(
                    f"Invalid execution transition: "
                    f"{self.state.value} -> {target.value}"
                )

            self.state = target

            if target == ExecutionState.RUNNING:
                if self._started_monotonic is None:
                    self._started_monotonic = time.monotonic()

            if target in TERMINAL_STATES:
                self._completed_monotonic = time.monotonic()

    def start(self) -> None:
        self.transition(ExecutionState.INITIALISING)
        self.transition(ExecutionState.RUNNING)

    def pause(self) -> None:
        self.transition(ExecutionState.PAUSED)

    def resume(self) -> None:
        self.transition(ExecutionState.RUNNING)

    def complete(self) -> None:
        self.transition(ExecutionState.COMPLETED)

    def fail(self) -> None:
        self.transition(ExecutionState.FAILED)

    def request_cancellation(
        self,
        reason: str = "Cancellation requested",
    ) -> None:
        with self._state_lock:
            if self.state in TERMINAL_STATES:
                return

            self.cancellation.cancel(reason)

            if self.state == ExecutionState.CREATED:
                self.state = ExecutionState.CANCELLED
                self._completed_monotonic = time.monotonic()
                return

            if self.state != ExecutionState.CANCELLING:
                self.state = ExecutionState.CANCELLING

    def mark_cancelled(self) -> None:
        self.transition(ExecutionState.CANCELLED)

    def mark_timed_out(self) -> None:
        self.transition(ExecutionState.TIMED_OUT)

    # -----------------------------------------------------------------
    # Runtime checks
    # -----------------------------------------------------------------

    def check_deadline(self) -> None:
        if self.deadline is None:
            return

        if utc_now() >= self.deadline:
            raise ExecutionDeadlineExceeded(
                f"Execution {self.execution_id} exceeded its deadline"
            )

    def check_active(self) -> None:
        self.cancellation.raise_if_cancelled()
        self.check_deadline()

        if self.state in TERMINAL_STATES:
            raise ExecutionTransitionError(
                f"Execution is already {self.state.value}"
            )

    def remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None

        remaining = (
            self.deadline - utc_now()
        ).total_seconds()

        return max(0.0, remaining)

    def elapsed_seconds(self) -> float:
        if self._started_monotonic is None:
            return 0.0

        end = (
            self._completed_monotonic
            if self._completed_monotonic is not None
            else time.monotonic()
        )

        return max(
            0.0,
            end - self._started_monotonic,
        )

    # -----------------------------------------------------------------
    # Hierarchical execution
    # -----------------------------------------------------------------

    def create_child(
        self,
        *,
        task_id: str | None = None,
        agent_id: str | None = None,
        component: str | None = None,
        timeout_seconds: float | None = None,
        resource_budget: ResourceBudget | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ExecutionContext":
        self.check_active()

        parent_remaining = self.remaining_seconds()

        if timeout_seconds is None:
            effective_timeout = parent_remaining
        elif parent_remaining is None:
            effective_timeout = timeout_seconds
        else:
            effective_timeout = min(
                timeout_seconds,
                parent_remaining,
            )

        child = ExecutionContext.create(
            task_id=task_id,
            agent_id=agent_id,
            component=component or self.component,
            timeout_seconds=effective_timeout,
            resource_budget=resource_budget,
            metadata={
                **self.metadata,
                **dict(metadata or {}),
            },
        )

        child.parent_execution_id = self.execution_id
        child.correlation_id = self.correlation_id

        return child

    # -----------------------------------------------------------------
    # Serialisation
    # -----------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "correlation_id": self.correlation_id,
            "parent_execution_id": self.parent_execution_id,
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "component": self.component,
            "created_at": self.created_at.isoformat(),
            "deadline": (
                self.deadline.isoformat()
                if self.deadline
                else None
            ),
            "state": self.state.value,
            "elapsed_seconds": self.elapsed_seconds(),
            "remaining_seconds": self.remaining_seconds(),
            "cancelled": self.cancellation.is_cancelled,
            "cancellation_reason": self.cancellation.reason,
            "resource_budget": self.resource_budget.snapshot(),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------
# Context propagation
# ---------------------------------------------------------------------

_current_execution: contextvars.ContextVar[
    ExecutionContext | None
] = contextvars.ContextVar(
    "nexus_execution_context",
    default=None,
)


class ExecutionScope:
    """Bind an execution context to the current async context."""

    def __init__(
        self,
        context: ExecutionContext,
    ) -> None:
        self.context = context
        self._token = None

    def __enter__(self) -> ExecutionContext:
        self._token = _current_execution.set(
            self.context
        )
        return self.context

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        exc_traceback: Any,
    ) -> None:
        if self._token is not None:
            _current_execution.reset(self._token)


def get_current_execution() -> ExecutionContext | None:
    return _current_execution.get()


def require_current_execution() -> ExecutionContext:
    context = get_current_execution()

    if context is None:
        raise RuntimeError(
            "No active NEXUS execution context"
        )

    return context


__all__ = [
    "ExecutionState",
    "ExecutionTransitionError",
    "ExecutionCancelledError",
    "ExecutionDeadlineExceeded",
    "ResourceBudgetExceeded",
    "ResourceBudget",
    "CancellationToken",
    "ExecutionContext",
    "ExecutionScope",
    "get_current_execution",
    "require_current_execution",
]