"""
NEXUS Execution Manager.

Central registry and coordinator for execution contexts.

Responsibilities:
- Register and retrieve executions.
- Enforce concurrent execution limits.
- Track execution lifecycle.
- Create hierarchical child executions.
- Cancel individual or grouped executions.
- Enforce manager-level shutdown.
- Expose operational snapshots.
- Retain bounded execution history.

This is an in-process manager. Distributed execution coordination
will require a persistent shared backend and scheduler.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from nexus.core.context import (
    ExecutionContext,
    ExecutionState,
    ExecutionTransitionError,
    TERMINAL_STATES,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ExecutionManagerError(RuntimeError):
    pass


class ExecutionNotFoundError(ExecutionManagerError):
    pass


class ExecutionCapacityError(ExecutionManagerError):
    pass


class ExecutionManagerClosedError(ExecutionManagerError):
    pass


@dataclass(slots=True)
class ExecutionManagerConfig:
    max_concurrent_executions: int = 32
    history_limit: int = 1000
    cleanup_interval_seconds: float = 30.0
    automatic_cleanup: bool = True

    def __post_init__(self) -> None:
        if self.max_concurrent_executions < 1:
            raise ValueError(
                "max_concurrent_executions must be positive"
            )

        if self.history_limit < 0:
            raise ValueError(
                "history_limit cannot be negative"
            )

        if self.cleanup_interval_seconds <= 0:
            raise ValueError(
                "cleanup_interval_seconds must be positive"
            )


@dataclass(slots=True)
class ExecutionStatistics:
    total_registered: int = 0
    total_completed: int = 0
    total_failed: int = 0
    total_cancelled: int = 0
    total_timed_out: int = 0
    rejected_capacity: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "total_registered": self.total_registered,
            "total_completed": self.total_completed,
            "total_failed": self.total_failed,
            "total_cancelled": self.total_cancelled,
            "total_timed_out": self.total_timed_out,
            "rejected_capacity": self.rejected_capacity,
        }


@dataclass(slots=True)
class ExecutionHistoryEntry:
    execution_id: str
    correlation_id: str
    task_id: str | None
    agent_id: str | None
    final_state: ExecutionState
    created_at: datetime
    finished_at: datetime
    elapsed_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ExecutionManager:
    """
    Owns active execution contexts and bounded historical records.

    The manager does not execute arbitrary user code itself.
    It provides lifecycle coordination for higher-level schedulers.
    """

    def __init__(
        self,
        config: ExecutionManagerConfig | None = None,
    ) -> None:
        self.config = config or ExecutionManagerConfig()

        self._active: dict[str, ExecutionContext] = {}
        self._history: deque[ExecutionHistoryEntry] = deque(
            maxlen=self.config.history_limit or None
        )

        self._statistics = ExecutionStatistics()

        self._lock = threading.RLock()
        self._capacity = asyncio.Semaphore(
            self.config.max_concurrent_executions
        )

        self._closed = False
        self._cleanup_task: asyncio.Task[None] | None = None

        self._registered_at = utc_now()

    # -----------------------------------------------------------------
    # Manager state
    # -----------------------------------------------------------------

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def history_count(self) -> int:
        with self._lock:
            return len(self._history)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ExecutionManagerClosedError(
                "Execution manager is closed"
            )

    # -----------------------------------------------------------------
    # Registration
    # -----------------------------------------------------------------

    def register(
        self,
        context: ExecutionContext,
    ) -> ExecutionContext:
        self._ensure_open()

        with self._lock:
            if context.execution_id in self._active:
                raise ExecutionManagerError(
                    f"Execution already registered: "
                    f"{context.execution_id}"
                )

            if context.state in TERMINAL_STATES:
                raise ExecutionManagerError(
                    "Cannot register a terminal execution"
                )

            if len(self._active) >= (
                self.config.max_concurrent_executions
            ):
                self._statistics.rejected_capacity += 1
                raise ExecutionCapacityError(
                    "Maximum concurrent execution capacity reached"
                )

            self._active[context.execution_id] = context
            self._statistics.total_registered += 1

        return context

    def create_execution(
        self,
        **kwargs: Any,
    ) -> ExecutionContext:
        self._ensure_open()

        context = ExecutionContext.create(**kwargs)
        return self.register(context)

    def create_child(
        self,
        parent_execution_id: str,
        **kwargs: Any,
    ) -> ExecutionContext:
        parent = self.get(parent_execution_id)

        if parent is None:
            raise ExecutionNotFoundError(
                f"Parent execution not found: "
                f"{parent_execution_id}"
            )

        child = parent.create_child(**kwargs)
        return self.register(child)

    # -----------------------------------------------------------------
    # Retrieval
    # -----------------------------------------------------------------

    def get(
        self,
        execution_id: str,
    ) -> ExecutionContext | None:
        with self._lock:
            return self._active.get(execution_id)

    def require(
        self,
        execution_id: str,
    ) -> ExecutionContext:
        context = self.get(execution_id)

        if context is None:
            raise ExecutionNotFoundError(
                f"Execution not found: {execution_id}"
            )

        return context

    def list_active(
        self,
        *,
        state: ExecutionState | None = None,
        task_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[ExecutionContext]:
        with self._lock:
            contexts = list(self._active.values())

        if state is not None:
            contexts = [
                item for item in contexts
                if item.state == state
            ]

        if task_id is not None:
            contexts = [
                item for item in contexts
                if item.task_id == task_id
            ]

        if agent_id is not None:
            contexts = [
                item for item in contexts
                if item.agent_id == agent_id
            ]

        return contexts

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    def start_execution(
        self,
        execution_id: str,
    ) -> ExecutionContext:
        context = self.require(execution_id)
        context.start()
        return context

    def complete_execution(
        self,
        execution_id: str,
    ) -> ExecutionHistoryEntry:
        return self._finalise(
            execution_id,
            ExecutionState.COMPLETED,
        )

    def fail_execution(
        self,
        execution_id: str,
    ) -> ExecutionHistoryEntry:
        return self._finalise(
            execution_id,
            ExecutionState.FAILED,
        )

    def cancel_execution(
        self,
        execution_id: str,
        reason: str = "Cancelled by execution manager",
    ) -> bool:
        context = self.get(execution_id)

        if context is None:
            return False

        context.request_cancellation(reason)

        if context.state == ExecutionState.CANCELLED:
            self._record_terminal(context)

        return True

    def mark_cancelled(
        self,
        execution_id: str,
    ) -> ExecutionHistoryEntry:
        context = self.require(execution_id)

        if context.state == ExecutionState.CANCELLING:
            context.mark_cancelled()
        elif context.state == ExecutionState.CREATED:
            context.request_cancellation()

        if context.state != ExecutionState.CANCELLED:
            raise ExecutionTransitionError(
                "Execution has not entered the cancelled state"
            )

        return self._record_terminal(context)

    def mark_timed_out(
        self,
        execution_id: str,
    ) -> ExecutionHistoryEntry:
        context = self.require(execution_id)

        context.mark_timed_out()

        return self._record_terminal(context)

    def _finalise(
        self,
        execution_id: str,
        final_state: ExecutionState,
    ) -> ExecutionHistoryEntry:
        context = self.require(execution_id)

        if final_state == ExecutionState.COMPLETED:
            context.complete()
        elif final_state == ExecutionState.FAILED:
            context.fail()
        else:
            raise ValueError(
                f"Unsupported final state: {final_state}"
            )

        return self._record_terminal(context)

    # -----------------------------------------------------------------
    # History
    # -----------------------------------------------------------------

    def _record_terminal(
        self,
        context: ExecutionContext,
    ) -> ExecutionHistoryEntry:
        if context.state not in TERMINAL_STATES:
            raise ExecutionManagerError(
                "Only terminal executions can enter history"
            )

        with self._lock:
            existing = self._active.pop(
                context.execution_id,
                None,
            )

            if existing is None:
                raise ExecutionManagerError(
                    "Execution has already been finalised or removed"
                )

            finished_at = utc_now()

            entry = ExecutionHistoryEntry(
                execution_id=context.execution_id,
                correlation_id=context.correlation_id,
                task_id=context.task_id,
                agent_id=context.agent_id,
                final_state=context.state,
                created_at=context.created_at,
                finished_at=finished_at,
                elapsed_seconds=context.elapsed_seconds(),
                metadata=dict(context.metadata),
            )

            if self.config.history_limit > 0:
                self._history.append(entry)

            if context.state == ExecutionState.COMPLETED:
                self._statistics.total_completed += 1
            elif context.state == ExecutionState.FAILED:
                self._statistics.total_failed += 1
            elif context.state == ExecutionState.CANCELLED:
                self._statistics.total_cancelled += 1
            elif context.state == ExecutionState.TIMED_OUT:
                self._statistics.total_timed_out += 1

            return entry

    def list_history(
        self,
        *,
        limit: int | None = None,
        state: ExecutionState | None = None,
    ) -> list[ExecutionHistoryEntry]:
        with self._lock:
            entries = list(self._history)

        if state is not None:
            entries = [
                item for item in entries
                if item.final_state == state
            ]

        if limit is not None:
            if limit < 0:
                raise ValueError("limit cannot be negative")

            entries = entries[-limit:] if limit else []

        return entries

    # -----------------------------------------------------------------
    # Cleanup and capacity
    # -----------------------------------------------------------------

    def cleanup_terminal_executions(self) -> int:
        """
        Finalise terminal contexts that were transitioned directly
        by another component rather than through this manager.
        """

        with self._lock:
            terminal = [
                context
                for context in self._active.values()
                if context.state in TERMINAL_STATES
            ]

        cleaned = 0

        for context in terminal:
            try:
                self._record_terminal(context)
                cleaned += 1
            except ExecutionManagerError:
                continue

        return cleaned

    async def acquire_capacity(self) -> None:
        self._ensure_open()
        await self._capacity.acquire()

    def release_capacity(self) -> None:
        self._capacity.release()

    async def execution_slot(self):
        """
        Async capacity guard.

        Use with:
            async with manager.execution_slot():
                ...
        """
        manager = self

        class Slot:
            async def __aenter__(self):
                await manager.acquire_capacity()
                return manager

            async def __aexit__(
                self,
                exc_type,
                exc_value,
                traceback,
            ):
                manager.release_capacity()

        return Slot()

    # -----------------------------------------------------------------
    # Background maintenance
    # -----------------------------------------------------------------

    async def start_maintenance(self) -> None:
        self._ensure_open()

        if not self.config.automatic_cleanup:
            return

        if self._cleanup_task is not None:
            return

        self._cleanup_task = asyncio.create_task(
            self._maintenance_loop(),
            name="nexus-execution-maintenance",
        )

    async def _maintenance_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(
                self.config.cleanup_interval_seconds
            )

            if self._closed:
                break

            self.cleanup_terminal_executions()

    async def stop_maintenance(self) -> None:
        task = self._cleanup_task

        if task is None:
            return

        self._cleanup_task = None
        task.cancel()

        try:
            await task
        except asyncio.CancelledError:
            pass

    # -----------------------------------------------------------------
    # Shutdown
    # -----------------------------------------------------------------

    async def shutdown(
        self,
        *,
        cancel_active: bool = True,
        timeout_seconds: float = 10.0,
    ) -> None:
        if timeout_seconds < 0:
            raise ValueError(
                "timeout_seconds cannot be negative"
            )

        if self._closed:
            return

        self._closed = True

        await self.stop_maintenance()

        if not cancel_active:
            return

        with self._lock:
            contexts = list(self._active.values())

        for context in contexts:
            context.request_cancellation(
                "Execution manager shutting down"
            )

        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline:
            self.cleanup_terminal_executions()

            if self.active_count == 0:
                return

            await asyncio.sleep(0.05)

        # Remaining contexts are cooperative tasks that have not
        # acknowledged cancellation. Preserve them as active rather
        # than falsely claiming they were safely terminated.

    # -----------------------------------------------------------------
    # Observability
    # -----------------------------------------------------------------

    def statistics(self) -> dict[str, Any]:
        with self._lock:
            active = list(self._active.values())

            state_counts = {
                state.value: sum(
                    item.state == state
                    for item in active
                )
                for state in ExecutionState
            }

            return {
                "registered_at": self._registered_at.isoformat(),
                "closed": self._closed,
                "active_count": len(active),
                "history_count": len(self._history),
                "max_concurrent_executions": (
                    self.config.max_concurrent_executions
                ),
                "states": state_counts,
                "totals": self._statistics.snapshot(),
            }

    def snapshot(self) -> dict[str, Any]:
        return {
            "statistics": self.statistics(),
            "active_executions": [
                item.snapshot()
                for item in self.list_active()
            ],
            "recent_history": [
                {
                    "execution_id": item.execution_id,
                    "final_state": item.final_state.value,
                    "finished_at": item.finished_at.isoformat(),
                    "elapsed_seconds": item.elapsed_seconds,
                }
                for item in self.list_history(limit=20)
            ],
        }


__all__ = [
    "ExecutionManagerError",
    "ExecutionNotFoundError",
    "ExecutionCapacityError",
    "ExecutionManagerClosedError",
    "ExecutionManagerConfig",
    "ExecutionStatistics",
    "ExecutionHistoryEntry",
    "ExecutionManager",
]