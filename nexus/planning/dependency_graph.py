"""
NEXUS Task Dependency Graph.

A directed acyclic graph (DAG) engine for representing complex work.

Capabilities:
- Task registration and dependency validation.
- Cycle detection.
- Topological ordering.
- Parallel execution layer discovery.
- Dependency readiness evaluation.
- Failure propagation.
- Retry-aware task states.
- Critical path calculation.
- Graph snapshots and deterministic inspection.

This module plans task relationships. It does not execute tasks.
Execution is delegated to the orchestration and runtime layers.
"""

from __future__ import annotations

import heapq
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping


class GraphError(RuntimeError):
    pass


class DuplicateTaskError(GraphError):
    pass


class UnknownTaskError(GraphError):
    pass


class DependencyCycleError(GraphError):
    pass


class InvalidDependencyError(GraphError):
    pass


class TaskGraphState(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


TERMINAL_TASK_STATES = {
    TaskGraphState.COMPLETED,
    TaskGraphState.FAILED,
    TaskGraphState.CANCELLED,
}


@dataclass(slots=True)
class GraphTask:
    task_id: str
    name: str
    dependencies: set[str] = field(default_factory=set)
    estimated_duration: float = 1.0
    priority: int = 100
    state: TaskGraphState = TaskGraphState.PENDING
    metadata: dict[str, Any] = field(default_factory=dict)
    result_reference: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id cannot be empty")

        if not self.name.strip():
            raise ValueError("name cannot be empty")

        if self.estimated_duration < 0:
            raise ValueError(
                "estimated_duration cannot be negative"
            )


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    source: str
    target: str


@dataclass(frozen=True, slots=True)
class ExecutionLayer:
    index: int
    task_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CriticalPath:
    task_ids: tuple[str, ...]
    estimated_duration: float


class TaskDependencyGraph:
    """
    Thread-safe task dependency graph.

    Edges point from prerequisites to dependent tasks.

    Example:
        A -> C
        B -> C
        C -> D

    A and B can run concurrently. C waits for both.
    D waits for C.
    """

    def __init__(self) -> None:
        self._tasks: dict[str, GraphTask] = {}
        self._dependents: dict[str, set[str]] = defaultdict(set)
        self._lock = threading.RLock()
        self._revision = 0

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    @property
    def task_count(self) -> int:
        with self._lock:
            return len(self._tasks)

    @property
    def edge_count(self) -> int:
        with self._lock:
            return sum(
                len(task.dependencies)
                for task in self._tasks.values()
            )

    # ---------------------------------------------------------------
    # Registration
    # ---------------------------------------------------------------

    def add_task(self, task: GraphTask) -> None:
        with self._lock:
            if task.task_id in self._tasks:
                raise DuplicateTaskError(
                    f"Task already exists: {task.task_id}"
                )

            if task.task_id in task.dependencies:
                raise DependencyCycleError(
                    "A task cannot depend on itself"
                )

            missing = task.dependencies.difference(
                self._tasks
            )

            if missing:
                raise UnknownTaskError(
                    f"Unknown prerequisites: {sorted(missing)}"
                )

            self._tasks[task.task_id] = task

            for dependency in task.dependencies:
                self._dependents[dependency].add(
                    task.task_id
                )

            self._revision += 1

            if self._has_cycle_unlocked():
                self._remove_task_unlocked(task.task_id)
                raise DependencyCycleError(
                    "Adding task would create a dependency cycle"
                )

            self._refresh_ready_states_unlocked()

    def add_tasks(
        self,
        tasks: Iterable[GraphTask],
    ) -> None:
        """
        Add a group atomically.

        All prerequisite IDs must exist either in the current graph
        or in the submitted group.
        """

        batch = list(tasks)

        with self._lock:
            original_tasks = dict(self._tasks)
            original_dependents = {
                key: set(value)
                for key, value in self._dependents.items()
            }
            original_revision = self._revision

            try:
                batch_ids = [
                    task.task_id
                    for task in batch
                ]

                if len(batch_ids) != len(set(batch_ids)):
                    raise DuplicateTaskError(
                        "Batch contains duplicate task IDs"
                    )

                existing = set(self._tasks)
                submitted = set(batch_ids)

                duplicates = existing.intersection(submitted)

                if duplicates:
                    raise DuplicateTaskError(
                        f"Tasks already exist: {sorted(duplicates)}"
                    )

                for task in batch:
                    missing = (
                        task.dependencies
                        - existing
                        - submitted
                    )

                    if missing:
                        raise UnknownTaskError(
                            f"Unknown prerequisites for "
                            f"{task.task_id}: {sorted(missing)}"
                        )

                    if task.task_id in task.dependencies:
                        raise DependencyCycleError(
                            f"Self-dependency: {task.task_id}"
                        )

                for task in batch:
                    self._tasks[task.task_id] = task

                    for dependency in task.dependencies:
                        self._dependents[dependency].add(
                            task.task_id
                        )

                if self._has_cycle_unlocked():
                    raise DependencyCycleError(
                        "Batch introduces a dependency cycle"
                    )

                self._revision += 1
                self._refresh_ready_states_unlocked()

            except Exception:
                self._tasks = original_tasks
                self._dependents = defaultdict(
                    set,
                    original_dependents,
                )
                self._revision = original_revision
                raise

    def _remove_task_unlocked(self, task_id: str) -> None:
        task = self._tasks.pop(task_id, None)

        if task is None:
            return

        for dependency in task.dependencies:
            self._dependents[dependency].discard(task_id)

        self._dependents.pop(task_id, None)

    # ---------------------------------------------------------------
    # Retrieval
    # ---------------------------------------------------------------

    def get_task(self, task_id: str) -> GraphTask:
        with self._lock:
            task = self._tasks.get(task_id)

            if task is None:
                raise UnknownTaskError(
                    f"Unknown task: {task_id}"
                )

            return task

    def tasks(self) -> tuple[GraphTask, ...]:
        with self._lock:
            return tuple(
                self._tasks[key]
                for key in sorted(self._tasks)
            )

    def dependencies_of(self, task_id: str) -> tuple[str, ...]:
        task = self.get_task(task_id)

        return tuple(sorted(task.dependencies))

    def dependents_of(self, task_id: str) -> tuple[str, ...]:
        with self._lock:
            if task_id not in self._tasks:
                raise UnknownTaskError(task_id)

            return tuple(
                sorted(self._dependents[task_id])
            )

    # ---------------------------------------------------------------
    # Graph algorithms
    # ---------------------------------------------------------------

    def _indegree_unlocked(self) -> dict[str, int]:
        return {
            task_id: len(task.dependencies)
            for task_id, task in self._tasks.items()
        }

    def _has_cycle_unlocked(self) -> bool:
        indegree = self._indegree_unlocked()

        queue = deque(
            task_id
            for task_id, degree in indegree.items()
            if degree == 0
        )

        visited = 0

        while queue:
            current = queue.popleft()
            visited += 1

            for dependent in self._dependents[current]:
                indegree[dependent] -= 1

                if indegree[dependent] == 0:
                    queue.append(dependent)

        return visited != len(self._tasks)

    def has_cycle(self) -> bool:
        with self._lock:
            return self._has_cycle_unlocked()

    def topological_order(self) -> tuple[str, ...]:
        with self._lock:
            indegree = self._indegree_unlocked()

            queue = [
                task_id
                for task_id, degree in indegree.items()
                if degree == 0
            ]

            heapq.heapify(queue)

            ordered: list[str] = []

            while queue:
                current = heapq.heappop(queue)
                ordered.append(current)

                for dependent in sorted(
                    self._dependents[current]
                ):
                    indegree[dependent] -= 1

                    if indegree[dependent] == 0:
                        heapq.heappush(queue, dependent)

            if len(ordered) != len(self._tasks):
                raise DependencyCycleError(
                    "Cannot order a cyclic task graph"
                )

            return tuple(ordered)

    def execution_layers(self) -> tuple[ExecutionLayer, ...]:
        """
        Return dependency-safe parallel execution layers.

        Tasks in the same layer have no dependency relationship
        requiring one to finish before another starts.
        """

        with self._lock:
            indegree = self._indegree_unlocked()

            ready = sorted(
                task_id
                for task_id, degree in indegree.items()
                if degree == 0
            )

            layers: list[ExecutionLayer] = []
            visited = 0
            layer_index = 0

            while ready:
                current_layer = tuple(ready)
                layers.append(
                    ExecutionLayer(
                        index=layer_index,
                        task_ids=current_layer,
                    )
                )

                next_ready: list[str] = []

                for current in current_layer:
                    visited += 1

                    for dependent in self._dependents[current]:
                        indegree[dependent] -= 1

                        if indegree[dependent] == 0:
                            next_ready.append(dependent)

                ready = sorted(next_ready)
                layer_index += 1

            if visited != len(self._tasks):
                raise DependencyCycleError(
                    "Cannot generate layers for cyclic graph"
                )

            return tuple(layers)

    def critical_path(self) -> CriticalPath:
        """
        Calculate the longest estimated-duration path.

        Uses dynamic programming over topological order.
        """

        with self._lock:
            order = self.topological_order()

            longest: dict[str, float] = {}
            previous: dict[str, str | None] = {}

            for task_id in order:
                task = self._tasks[task_id]

                if not task.dependencies:
                    longest[task_id] = task.estimated_duration
                    previous[task_id] = None
                    continue

                best_dependency = max(
                    task.dependencies,
                    key=lambda item: (
                        longest[item],
                        item,
                    ),
                )

                longest[task_id] = (
                    longest[best_dependency]
                    + task.estimated_duration
                )

                previous[task_id] = best_dependency

            if not longest:
                return CriticalPath((), 0.0)

            endpoint = max(
                longest,
                key=lambda item: (longest[item], item),
            )

            path: list[str] = []
            current: str | None = endpoint

            while current is not None:
                path.append(current)
                current = previous[current]

            path.reverse()

            return CriticalPath(
                task_ids=tuple(path),
                estimated_duration=longest[endpoint],
            )

    # ---------------------------------------------------------------
    # Readiness and state
    # ---------------------------------------------------------------

    def _refresh_ready_states_unlocked(self) -> None:
        for task in self._tasks.values():
            if task.state != TaskGraphState.PENDING:
                continue

            dependencies = [
                self._tasks[item]
                for item in task.dependencies
            ]

            if any(
                item.state in {
                    TaskGraphState.FAILED,
                    TaskGraphState.BLOCKED,
                    TaskGraphState.CANCELLED,
                }
                for item in dependencies
            ):
                task.state = TaskGraphState.BLOCKED

            elif all(
                item.state == TaskGraphState.COMPLETED
                for item in dependencies
            ):
                task.state = TaskGraphState.READY

    def ready_tasks(self) -> tuple[GraphTask, ...]:
        with self._lock:
            self._refresh_ready_states_unlocked()

            ready = [
                task
                for task in self._tasks.values()
                if task.state == TaskGraphState.READY
            ]

            ready.sort(
                key=lambda item: (
                    item.priority,
                    item.task_id,
                )
            )

            return tuple(ready)

    def update_state(
        self,
        task_id: str,
        state: TaskGraphState,
        *,
        result_reference: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            task = self._tasks.get(task_id)

            if task is None:
                raise UnknownTaskError(task_id)

            allowed = {
                TaskGraphState.PENDING: {
                    TaskGraphState.READY,
                    TaskGraphState.BLOCKED,
                    TaskGraphState.CANCELLED,
                },
                TaskGraphState.READY: {
                    TaskGraphState.RUNNING,
                    TaskGraphState.CANCELLED,
                },
                TaskGraphState.RUNNING: {
                    TaskGraphState.COMPLETED,
                    TaskGraphState.FAILED,
                    TaskGraphState.CANCELLED,
                },
                TaskGraphState.FAILED: {
                    TaskGraphState.PENDING,
                },
                TaskGraphState.BLOCKED: {
                    TaskGraphState.PENDING,
                    TaskGraphState.CANCELLED,
                },
                TaskGraphState.COMPLETED: set(),
                TaskGraphState.CANCELLED: set(),
            }

            if state not in allowed[task.state]:
                raise GraphError(
                    f"Invalid task transition: "
                    f"{task.state.value} -> {state.value}"
                )

            if (
                state == TaskGraphState.READY
                and any(
                    self._tasks[item].state
                    != TaskGraphState.COMPLETED
                    for item in task.dependencies
                )
            ):
                raise InvalidDependencyError(
                    "Task cannot become ready before "
                    "all prerequisites complete"
                )

            task.state = state
            task.result_reference = result_reference
            task.error = error

            self._revision += 1

            if state in {
                TaskGraphState.COMPLETED,
                TaskGraphState.FAILED,
                TaskGraphState.BLOCKED,
                TaskGraphState.CANCELLED,
            }:
                self._refresh_ready_states_unlocked()

    # ---------------------------------------------------------------
    # Failure propagation
    # ---------------------------------------------------------------

    def block_descendants(
        self,
        task_id: str,
    ) -> tuple[str, ...]:
        with self._lock:
            if task_id not in self._tasks:
                raise UnknownTaskError(task_id)

            blocked: list[str] = []
            queue = deque(self._dependents[task_id])
            visited: set[str] = set()

            while queue:
                current = queue.popleft()

                if current in visited:
                    continue

                visited.add(current)

                task = self._tasks[current]

                if task.state in {
                    TaskGraphState.PENDING,
                    TaskGraphState.READY,
                }:
                    task.state = TaskGraphState.BLOCKED
                    blocked.append(current)

                queue.extend(self._dependents[current])

            if blocked:
                self._revision += 1

            return tuple(sorted(blocked))

    # ---------------------------------------------------------------
    # Graph inspection
    # ---------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "revision": self._revision,
                "task_count": len(self._tasks),
                "edge_count": sum(
                    len(task.dependencies)
                    for task in self._tasks.values()
                ),
                "tasks": [
                    {
                        "task_id": task.task_id,
                        "name": task.name,
                        "dependencies": sorted(
                            task.dependencies
                        ),
                        "dependents": sorted(
                            self._dependents[task.task_id]
                        ),
                        "estimated_duration": (
                            task.estimated_duration
                        ),
                        "priority": task.priority,
                        "state": task.state.value,
                        "metadata": dict(task.metadata),
                        "result_reference": (
                            task.result_reference
                        ),
                        "error": task.error,
                    }
                    for task in sorted(
                        self._tasks.values(),
                        key=lambda item: item.task_id,
                    )
                ],
            }


__all__ = [
    "GraphError",
    "DuplicateTaskError",
    "UnknownTaskError",
    "DependencyCycleError",
    "InvalidDependencyError",
    "TaskGraphState",
    "GraphTask",
    "DependencyEdge",
    "ExecutionLayer",
    "CriticalPath",
    "TaskDependencyGraph",
]