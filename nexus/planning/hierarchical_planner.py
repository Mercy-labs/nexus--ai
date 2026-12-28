"""
NEXUS Hierarchical Task Planner.

Transforms high-level objectives into structured task hierarchies.

Capabilities:
- Hierarchical objective decomposition.
- Task and subtask representation.
- Dependency-aware planning.
- Planning constraints and resource estimates.
- Plan validation.
- Deterministic plan compilation into a DAG.
- Plan revision tracking.
- Completion and coverage analysis.

This is the structural planning layer. Strategic reasoning,
LLM-based decomposition, search and autonomous plan refinement
will integrate with it through separate interfaces.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable

from nexus.planning.dependency_graph import (
    GraphTask,
    TaskDependencyGraph,
    TaskGraphState,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PlanningError(RuntimeError):
    pass


class PlanValidationError(PlanningError):
    pass


class PlanCompilationError(PlanningError):
    pass


class ObjectiveState(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PlanState(str, Enum):
    DRAFT = "draft"
    VALIDATED = "validated"
    READY = "ready"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class PlanningConstraints:
    max_depth: int = 12
    max_tasks: int = 500
    max_children_per_task: int = 50
    max_estimated_duration: float | None = None
    allow_parallelism: bool = True
    require_task_descriptions: bool = True
    require_success_criteria: bool = True

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ValueError("max_depth must be positive")

        if self.max_tasks < 1:
            raise ValueError("max_tasks must be positive")

        if self.max_children_per_task < 1:
            raise ValueError(
                "max_children_per_task must be positive"
            )

        if (
            self.max_estimated_duration is not None
            and self.max_estimated_duration <= 0
        ):
            raise ValueError(
                "max_estimated_duration must be positive"
            )


@dataclass(slots=True)
class PlanTask:
    task_id: str
    title: str
    description: str
    success_criteria: list[str] = field(
        default_factory=list
    )

    parent_id: str | None = None
    dependencies: set[str] = field(default_factory=set)

    estimated_duration: float = 1.0
    priority: int = 100

    depth: int = 0
    state: TaskGraphState = TaskGraphState.PENDING

    assigned_agent: str | None = None
    required_capabilities: set[str] = field(
        default_factory=set
    )

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id cannot be empty")

        if not self.title.strip():
            raise ValueError("title cannot be empty")

        if self.estimated_duration < 0:
            raise ValueError(
                "estimated_duration cannot be negative"
            )


@dataclass(slots=True)
class Objective:
    objective_id: str
    title: str
    description: str
    success_criteria: list[str] = field(
        default_factory=list
    )

    state: ObjectiveState = ObjectiveState.OPEN
    root_task_ids: list[str] = field(
        default_factory=list
    )

    metadata: dict[str, Any] = field(
        default_factory=dict
    )


@dataclass(slots=True)
class PlanValidationIssue:
    code: str
    message: str
    task_id: str | None = None
    severity: str = "error"


@dataclass(slots=True)
class PlanValidationReport:
    valid: bool
    issues: list[PlanValidationIssue] = field(
        default_factory=list
    )
    warnings: list[str] = field(
        default_factory=list
    )
    checked_at: datetime = field(
        default_factory=utc_now
    )

    def snapshot(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "issues": [
                {
                    "code": issue.code,
                    "message": issue.message,
                    "task_id": issue.task_id,
                    "severity": issue.severity,
                }
                for issue in self.issues
            ],
            "warnings": list(self.warnings),
            "checked_at": self.checked_at.isoformat(),
        }


@dataclass(slots=True)
class Plan:
    plan_id: str
    objective: Objective

    tasks: dict[str, PlanTask] = field(
        default_factory=dict
    )

    state: PlanState = PlanState.DRAFT
    revision: int = 1

    created_at: datetime = field(
        default_factory=utc_now
    )

    updated_at: datetime = field(
        default_factory=utc_now
    )

    validation: PlanValidationReport | None = None

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def add_task(self, task: PlanTask) -> None:
        if task.task_id in self.tasks:
            raise PlanningError(
                f"Duplicate plan task: {task.task_id}"
            )

        self.tasks[task.task_id] = task
        self.updated_at = utc_now()
        self.revision += 1

    def get_task(self, task_id: str) -> PlanTask:
        try:
            return self.tasks[task_id]
        except KeyError as exc:
            raise PlanningError(
                f"Unknown plan task: {task_id}"
            ) from exc

    def children_of(self, task_id: str) -> tuple[PlanTask, ...]:
        if task_id not in self.tasks:
            raise PlanningError(
                f"Unknown parent task: {task_id}"
            )

        children = [
            task
            for task in self.tasks.values()
            if task.parent_id == task_id
        ]

        return tuple(
            sorted(
                children,
                key=lambda task: (
                    task.priority,
                    task.task_id,
                ),
            )
        )


class HierarchicalPlanner:
    """
    Builds and validates hierarchical execution plans.

    A planner instance can manage multiple independent plans.
    Each plan is compiled into its own dependency graph.
    """

    def __init__(
        self,
        constraints: PlanningConstraints | None = None,
    ) -> None:
        self.constraints = (
            constraints or PlanningConstraints()
        )

        self._plans: dict[str, Plan] = {}
        self._graphs: dict[
            str,
            TaskDependencyGraph,
        ] = {}

        self._lock = threading.RLock()

    # ---------------------------------------------------------------
    # Objective and plan creation
    # ---------------------------------------------------------------

    def create_objective(
        self,
        *,
        objective_id: str,
        title: str,
        description: str,
        success_criteria: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> Objective:
        if not objective_id.strip():
            raise ValueError(
                "objective_id cannot be empty"
            )

        if not title.strip():
            raise ValueError(
                "Objective title cannot be empty"
            )

        return Objective(
            objective_id=objective_id,
            title=title,
            description=description,
            success_criteria=list(success_criteria),
            metadata=dict(metadata or {}),
        )

    def create_plan(
        self,
        objective: Objective,
        *,
        plan_id: str | None = None,
    ) -> Plan:
        if plan_id is None:
            plan_id = hashlib.sha256(
                (
                    objective.objective_id
                    + objective.title
                    + utc_now().isoformat()
                ).encode("utf-8")
            ).hexdigest()[:24]

        with self._lock:
            if plan_id in self._plans:
                raise PlanningError(
                    f"Plan already exists: {plan_id}"
                )

            plan = Plan(
                plan_id=plan_id,
                objective=objective,
            )

            self._plans[plan_id] = plan

            return plan

    def get_plan(self, plan_id: str) -> Plan:
        with self._lock:
            try:
                return self._plans[plan_id]
            except KeyError as exc:
                raise PlanningError(
                    f"Unknown plan: {plan_id}"
                ) from exc

    # ---------------------------------------------------------------
    # Hierarchical decomposition
    # ---------------------------------------------------------------

    def add_task(
        self,
        plan_id: str,
        task: PlanTask,
    ) -> None:
        with self._lock:
            plan = self.get_plan(plan_id)

            if plan.state not in {
                PlanState.DRAFT,
                PlanState.VALIDATED,
            }:
                raise PlanningError(
                    "Cannot modify a plan in its current state"
                )

            if len(plan.tasks) >= self.constraints.max_tasks:
                raise PlanValidationError(
                    "Maximum plan task count exceeded"
                )

            if task.parent_id is not None:
                parent = plan.get_task(task.parent_id)

                expected_depth = parent.depth + 1

                if task.depth != expected_depth:
                    raise PlanValidationError(
                        f"Task {task.task_id} has depth "
                        f"{task.depth}; expected {expected_depth}"
                    )

                siblings = [
                    item
                    for item in plan.tasks.values()
                    if item.parent_id == task.parent_id
                ]

                if len(siblings) >= (
                    self.constraints.max_children_per_task
                ):
                    raise PlanValidationError(
                        "Maximum child count exceeded"
                    )

            elif task.depth != 0:
                raise PlanValidationError(
                    "Root tasks must have depth zero"
                )

            if task.depth >= self.constraints.max_depth:
                raise PlanValidationError(
                    "Maximum planning depth exceeded"
                )

            if task.parent_id == task.task_id:
                raise PlanValidationError(
                    "A task cannot be its own parent"
                )

            plan.add_task(task)

            if task.parent_id is None:
                plan.objective.root_task_ids.append(
                    task.task_id
                )

    def add_subtask(
        self,
        plan_id: str,
        parent_id: str,
        *,
        task_id: str,
        title: str,
        description: str,
        success_criteria: Iterable[str] = (),
        dependencies: Iterable[str] = (),
        estimated_duration: float = 1.0,
        priority: int = 100,
        required_capabilities: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> PlanTask:
        plan = self.get_plan(plan_id)
        parent = plan.get_task(parent_id)

        task = PlanTask(
            task_id=task_id,
            title=title,
            description=description,
            success_criteria=list(success_criteria),
            parent_id=parent_id,
            dependencies=set(dependencies),
            estimated_duration=estimated_duration,
            priority=priority,
            depth=parent.depth + 1,
            required_capabilities=set(
                required_capabilities
            ),
            metadata=dict(metadata or {}),
        )

        self.add_task(plan_id, task)

        return task

    # ---------------------------------------------------------------
    # Validation
    # ---------------------------------------------------------------

    def validate(self, plan_id: str) -> PlanValidationReport:
        plan = self.get_plan(plan_id)

        issues: list[PlanValidationIssue] = []
        warnings: list[str] = []

        if not plan.tasks:
            issues.append(
                PlanValidationIssue(
                    code="EMPTY_PLAN",
                    message="Plan contains no executable tasks",
                )
            )

        if (
            self.constraints.require_success_criteria
            and not plan.objective.success_criteria
        ):
            warnings.append(
                "Objective has no explicit success criteria"
            )

        total_duration = sum(
            task.estimated_duration
            for task in plan.tasks.values()
        )

        maximum_duration = (
            self.constraints.max_estimated_duration
        )

        if (
            maximum_duration is not None
            and total_duration > maximum_duration
        ):
            issues.append(
                PlanValidationIssue(
                    code="DURATION_LIMIT",
                    message=(
                        f"Total estimated work {total_duration} "
                        f"exceeds limit {maximum_duration}"
                    ),
                )
            )

        for task in plan.tasks.values():
            if (
                self.constraints.require_task_descriptions
                and not task.description.strip()
            ):
                issues.append(
                    PlanValidationIssue(
                        code="MISSING_DESCRIPTION",
                        message="Task description is required",
                        task_id=task.task_id,
                    )
                )

            if (
                self.constraints.require_success_criteria
                and not task.success_criteria
            ):
                warnings.append(
                    f"Task {task.task_id} has no success criteria"
                )

            if task.depth >= self.constraints.max_depth:
                issues.append(
                    PlanValidationIssue(
                        code="DEPTH_LIMIT",
                        message="Task exceeds depth limit",
                        task_id=task.task_id,
                    )
                )

            if task.parent_id is not None:
                if task.parent_id not in plan.tasks:
                    issues.append(
                        PlanValidationIssue(
                            code="MISSING_PARENT",
                            message="Parent task does not exist",
                            task_id=task.task_id,
                        )
                    )

            for dependency in task.dependencies:
                if dependency not in plan.tasks:
                    issues.append(
                        PlanValidationIssue(
                            code="MISSING_DEPENDENCY",
                            message=(
                                f"Unknown dependency: {dependency}"
                            ),
                            task_id=task.task_id,
                        )
                    )

                elif dependency == task.task_id:
                    issues.append(
                        PlanValidationIssue(
                            code="SELF_DEPENDENCY",
                            message=(
                                "Task cannot depend on itself"
                            ),
                            task_id=task.task_id,
                        )
                    )

        self._validate_parent_hierarchy(plan, issues)

        report = PlanValidationReport(
            valid=not issues,
            issues=issues,
            warnings=warnings,
        )

        plan.validation = report

        if report.valid:
            plan.state = PlanState.VALIDATED
        else:
            plan.state = PlanState.DRAFT

        return report

    def _validate_parent_hierarchy(
        self,
        plan: Plan,
        issues: list[PlanValidationIssue],
    ) -> None:
        for task in plan.tasks.values():
            visited: set[str] = set()
            current = task

            while current.parent_id is not None:
                if current.task_id in visited:
                    issues.append(
                        PlanValidationIssue(
                            code="PARENT_CYCLE",
                            message=(
                                "Cycle detected in parent hierarchy"
                            ),
                            task_id=task.task_id,
                        )
                    )
                    break

                visited.add(current.task_id)

                parent = plan.tasks.get(
                    current.parent_id
                )

                if parent is None:
                    break

                current = parent

    # ---------------------------------------------------------------
    # Compilation
    # ---------------------------------------------------------------

    def compile(
        self,
        plan_id: str,
    ) -> TaskDependencyGraph:
        plan = self.get_plan(plan_id)

        report = self.validate(plan_id)

        if not report.valid:
            raise PlanCompilationError(
                "Cannot compile invalid plan: "
                + "; ".join(
                    issue.message
                    for issue in report.issues
                )
            )

        graph = TaskDependencyGraph()

        graph_tasks = [
            GraphTask(
                task_id=task.task_id,
                name=task.title,
                dependencies=set(task.dependencies),
                estimated_duration=task.estimated_duration,
                priority=task.priority,
                state=task.state,
                metadata={
                    **task.metadata,
                    "description": task.description,
                    "parent_id": task.parent_id,
                    "depth": task.depth,
                    "success_criteria": (
                        task.success_criteria
                    ),
                    "required_capabilities": sorted(
                        task.required_capabilities
                    ),
                },
            )
            for task in plan.tasks.values()
        ]

        try:
            graph.add_tasks(graph_tasks)
        except Exception as exc:
            raise PlanCompilationError(
                f"Dependency graph compilation failed: {exc}"
            ) from exc

        with self._lock:
            self._graphs[plan_id] = graph
            plan.state = PlanState.READY

        return graph

    def get_graph(
        self,
        plan_id: str,
    ) -> TaskDependencyGraph:
        with self._lock:
            try:
                return self._graphs[plan_id]
            except KeyError as exc:
                raise PlanningError(
                    "Plan has not been compiled"
                ) from exc

    # ---------------------------------------------------------------
    # Progress and analysis
    # ---------------------------------------------------------------

    def progress(self, plan_id: str) -> dict[str, Any]:
        plan = self.get_plan(plan_id)

        total = len(plan.tasks)

        counts = {
            state.value: sum(
                task.state == state
                for task in plan.tasks.values()
            )
            for state in TaskGraphState
        }

        completed = counts[TaskGraphState.COMPLETED.value]

        return {
            "plan_id": plan.plan_id,
            "revision": plan.revision,
            "state": plan.state.value,
            "total_tasks": total,
            "completed_tasks": completed,
            "completion_ratio": (
                completed / total if total else 0.0
            ),
            "task_states": counts,
        }

    def parallelism_analysis(
        self,
        plan_id: str,
    ) -> dict[str, Any]:
        graph = self.get_graph(plan_id)

        layers = graph.execution_layers()

        return {
            "layer_count": len(layers),
            "layers": [
                {
                    "index": layer.index,
                    "task_ids": list(layer.task_ids),
                    "parallel_width": len(layer.task_ids),
                }
                for layer in layers
            ],
            "maximum_parallel_width": max(
                (
                    len(layer.task_ids)
                    for layer in layers
                ),
                default=0,
            ),
        }

    # ---------------------------------------------------------------
    # Plan inspection
    # ---------------------------------------------------------------

    def snapshot(self, plan_id: str) -> dict[str, Any]:
        plan = self.get_plan(plan_id)

        return {
            "plan_id": plan.plan_id,
            "revision": plan.revision,
            "state": plan.state.value,
            "created_at": plan.created_at.isoformat(),
            "updated_at": plan.updated_at.isoformat(),
            "objective": {
                "objective_id": plan.objective.objective_id,
                "title": plan.objective.title,
                "description": plan.objective.description,
                "success_criteria": (
                    plan.objective.success_criteria
                ),
                "root_task_ids": (
                    plan.objective.root_task_ids
                ),
            },
            "tasks": [
                {
                    "task_id": task.task_id,
                    "title": task.title,
                    "description": task.description,
                    "parent_id": task.parent_id,
                    "dependencies": sorted(
                        task.dependencies
                    ),
                    "depth": task.depth,
                    "priority": task.priority,
                    "estimated_duration": (
                        task.estimated_duration
                    ),
                    "state": task.state.value,
                    "assigned_agent": task.assigned_agent,
                    "required_capabilities": sorted(
                        task.required_capabilities
                    ),
                    "success_criteria": (
                        task.success_criteria
                    ),
                }
                for task in sorted(
                    plan.tasks.values(),
                    key=lambda item: (
                        item.depth,
                        item.priority,
                        item.task_id,
                    ),
                )
            ],
            "validation": (
                plan.validation.snapshot()
                if plan.validation
                else None
            ),
        }


__all__ = [
    "PlanningError",
    "PlanValidationError",
    "PlanCompilationError",
    "ObjectiveState",
    "PlanState",
    "PlanningConstraints",
    "PlanTask",
    "Objective",
    "PlanValidationIssue",
    "PlanValidationReport",
    "Plan",
    "HierarchicalPlanner",
]