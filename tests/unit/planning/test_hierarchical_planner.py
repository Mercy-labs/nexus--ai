"""
Comprehensive unit tests for the NEXUS hierarchical planner.

Coverage:
- Objective and plan creation
- Task hierarchy and decomposition
- Planning constraints
- Plan validation
- Dependency validation
- Plan compilation
- Execution-layer analysis
- Progress reporting
- Plan snapshots
- Error handling
"""

from __future__ import annotations

import pytest

from nexus.planning.dependency_graph import TaskGraphState
from nexus.planning.hierarchical_planner import (
    HierarchicalPlanner,
    PlanningConstraints,
    PlanTask,
    PlanState,
    ObjectiveState,
    PlanningError,
    PlanValidationError,
    PlanCompilationError,
)


@pytest.fixture
def planner() -> HierarchicalPlanner:
    return HierarchicalPlanner()


@pytest.fixture
def objective(planner: HierarchicalPlanner):
    return planner.create_objective(
        objective_id="objective-001",
        title="Build an autonomous research system",
        description=(
            "Develop a reliable autonomous system capable "
            "of planning, researching and executing tasks."
        ),
        success_criteria=[
            "The system can decompose objectives.",
            "The system can execute dependency-aware plans.",
            "The system can report execution progress.",
        ],
    )


@pytest.fixture
def plan(planner, objective):
    return planner.create_plan(
        objective,
        plan_id="plan-001",
    )


def create_task(
    task_id: str,
    title: str | None = None,
    *,
    parent_id: str | None = None,
    depth: int = 0,
    dependencies: set[str] | None = None,
    description: str = "A detailed task description.",
    success_criteria: list[str] | None = None,
    estimated_duration: float = 1.0,
) -> PlanTask:
    return PlanTask(
        task_id=task_id,
        title=title or f"Task {task_id}",
        description=description,
        success_criteria=(
            success_criteria
            if success_criteria is not None
            else ["The task is completed successfully."]
        ),
        parent_id=parent_id,
        dependencies=dependencies or set(),
        estimated_duration=estimated_duration,
        depth=depth,
    )


# ============================================================
# OBJECTIVE CREATION
# ============================================================


def test_create_objective(planner):
    objective = planner.create_objective(
        objective_id="obj-1",
        title="Research objective",
        description="Research a technical subject.",
        success_criteria=["Produce a verified report."],
    )

    assert objective.objective_id == "obj-1"
    assert objective.title == "Research objective"
    assert objective.description == "Research a technical subject."
    assert objective.state == ObjectiveState.OPEN
    assert objective.success_criteria == [
        "Produce a verified report."
    ]


def test_objective_metadata_is_preserved(planner):
    objective = planner.create_objective(
        objective_id="obj-2",
        title="Metadata objective",
        description="Test metadata.",
        metadata={
            "domain": "research",
            "priority": "high",
        },
    )

    assert objective.metadata["domain"] == "research"
    assert objective.metadata["priority"] == "high"


def test_empty_objective_id_is_rejected(planner):
    with pytest.raises(ValueError):
        planner.create_objective(
            objective_id="",
            title="Valid title",
            description="Description",
        )


def test_empty_objective_title_is_rejected(planner):
    with pytest.raises(ValueError):
        planner.create_objective(
            objective_id="obj-3",
            title="",
            description="Description",
        )


# ============================================================
# PLAN CREATION
# ============================================================


def test_create_plan(planner, objective):
    plan = planner.create_plan(
        objective,
        plan_id="plan-test",
    )

    assert plan.plan_id == "plan-test"
    assert plan.objective is objective
    assert plan.state == PlanState.DRAFT
    assert plan.revision == 1
    assert plan.tasks == {}


def test_duplicate_plan_id_is_rejected(planner, objective):
    planner.create_plan(
        objective,
        plan_id="duplicate",
    )

    with pytest.raises(PlanningError):
        planner.create_plan(
            objective,
            plan_id="duplicate",
        )


def test_get_existing_plan(planner, objective):
    created = planner.create_plan(
        objective,
        plan_id="lookup-plan",
    )

    retrieved = planner.get_plan("lookup-plan")

    assert retrieved is created


def test_get_unknown_plan_raises_error(planner):
    with pytest.raises(PlanningError):
        planner.get_plan("missing-plan")


# ============================================================
# TASK CREATION
# ============================================================


def test_add_root_task(planner, plan):
    task = create_task("root-1")

    planner.add_task(plan.plan_id, task)

    assert "root-1" in plan.tasks
    assert plan.tasks["root-1"] is task
    assert "root-1" in plan.objective.root_task_ids
    assert plan.revision == 2


def test_add_multiple_root_tasks(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("root-a"),
    )

    planner.add_task(
        plan.plan_id,
        create_task("root-b"),
    )

    assert len(plan.tasks) == 2
    assert set(plan.objective.root_task_ids) == {
        "root-a",
        "root-b",
    }


def test_duplicate_task_id_is_rejected(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("duplicate"),
    )

    with pytest.raises(PlanningError):
        planner.add_task(
            plan.plan_id,
            create_task("duplicate"),
        )


def test_add_subtask(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("parent"),
    )

    child = planner.add_subtask(
        plan.plan_id,
        "parent",
        task_id="child",
        title="Child task",
        description="Execute a subtask.",
        success_criteria=["Subtask completed."],
    )

    assert child.task_id == "child"
    assert child.parent_id == "parent"
    assert child.depth == 1
    assert child in plan.children_of("parent")


def test_nested_subtask_hierarchy(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("root"),
    )

    planner.add_subtask(
        plan.plan_id,
        "root",
        task_id="level-1",
        title="Level one",
        description="First decomposition level.",
    )

    planner.add_subtask(
        plan.plan_id,
        "level-1",
        task_id="level-2",
        title="Level two",
        description="Second decomposition level.",
    )

    assert plan.tasks["root"].depth == 0
    assert plan.tasks["level-1"].depth == 1
    assert plan.tasks["level-2"].depth == 2


def test_children_are_sorted_by_priority(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("parent"),
    )

    planner.add_subtask(
        plan.plan_id,
        "parent",
        task_id="low",
        title="Low priority",
        description="Lower priority task.",
        priority=90,
    )

    planner.add_subtask(
        plan.plan_id,
        "parent",
        task_id="high",
        title="High priority",
        description="Higher priority task.",
        priority=10,
    )

    children = plan.children_of("parent")

    assert [task.task_id for task in children] == [
        "high",
        "low",
    ]


def test_unknown_parent_is_rejected(planner, plan):
    with pytest.raises(PlanningError):
        planner.add_subtask(
            plan.plan_id,
            "unknown-parent",
            task_id="child",
            title="Child",
            description="A child task.",
        )


def test_children_of_unknown_task_is_rejected(planner, plan):
    with pytest.raises(PlanningError):
        plan.children_of("unknown-task")


# ============================================================
# TASK AND CONSTRAINT VALIDATION
# ============================================================


def test_empty_task_id_is_rejected():
    with pytest.raises(ValueError):
        create_task("")


def test_empty_task_title_is_rejected():
    with pytest.raises(ValueError):
        PlanTask(
            task_id="valid-id",
            title="",
            description="Description",
        )


def test_negative_estimated_duration_is_rejected():
    with pytest.raises(ValueError):
        PlanTask(
            task_id="negative-duration",
            title="Invalid task",
            description="Invalid duration.",
            estimated_duration=-1,
        )


def test_root_task_must_have_zero_depth(planner, plan):
    task = create_task(
        "invalid-root",
        depth=1,
    )

    with pytest.raises(PlanValidationError):
        planner.add_task(plan.plan_id, task)


def test_child_depth_must_match_parent(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("parent"),
    )

    invalid_child = create_task(
        "child",
        parent_id="parent",
        depth=2,
    )

    with pytest.raises(PlanValidationError):
        planner.add_task(
            plan.plan_id,
            invalid_child,
        )


def test_maximum_task_count_is_enforced():
    constrained_planner = HierarchicalPlanner(
        PlanningConstraints(max_tasks=2)
    )

    objective = constrained_planner.create_objective(
        objective_id="limited-objective",
        title="Limited plan",
        description="A limited plan.",
    )

    plan = constrained_planner.create_plan(
        objective,
        plan_id="limited-plan",
    )

    constrained_planner.add_task(
        plan.plan_id,
        create_task("task-1"),
    )

    constrained_planner.add_task(
        plan.plan_id,
        create_task("task-2"),
    )

    with pytest.raises(PlanValidationError):
        constrained_planner.add_task(
            plan.plan_id,
            create_task("task-3"),
        )


def test_maximum_children_per_task_is_enforced():
    constrained_planner = HierarchicalPlanner(
        PlanningConstraints(
            max_children_per_task=1
        )
    )

    objective = constrained_planner.create_objective(
        objective_id="child-objective",
        title="Child constraint",
        description="Test child limits.",
    )

    plan = constrained_planner.create_plan(
        objective,
        plan_id="child-plan",
    )

    constrained_planner.add_task(
        plan.plan_id,
        create_task("parent"),
    )

    constrained_planner.add_subtask(
        plan.plan_id,
        "parent",
        task_id="child-1",
        title="First child",
        description="First child task.",
    )

    with pytest.raises(PlanValidationError):
        constrained_planner.add_subtask(
            plan.plan_id,
            "parent",
            task_id="child-2",
            title="Second child",
            description="Second child task.",
        )


def test_maximum_depth_is_enforced():
    constrained_planner = HierarchicalPlanner(
        PlanningConstraints(max_depth=2)
    )

    objective = constrained_planner.create_objective(
        objective_id="depth-objective",
        title="Depth constraint",
        description="Test maximum depth.",
    )

    plan = constrained_planner.create_plan(
        objective,
        plan_id="depth-plan",
    )

    constrained_planner.add_task(
        plan.plan_id,
        create_task("root"),
    )

    constrained_planner.add_subtask(
        plan.plan_id,
        "root",
        task_id="child",
        title="Child",
        description="Depth one.",
    )

    with pytest.raises(PlanValidationError):
        constrained_planner.add_subtask(
            plan.plan_id,
            "child",
            task_id="grandchild",
            title="Grandchild",
            description="Depth two.",
        )


def test_invalid_planning_constraints_are_rejected():
    with pytest.raises(ValueError):
        PlanningConstraints(max_depth=0)

    with pytest.raises(ValueError):
        PlanningConstraints(max_tasks=0)

    with pytest.raises(ValueError):
        PlanningConstraints(max_children_per_task=0)

    with pytest.raises(ValueError):
        PlanningConstraints(max_estimated_duration=0)


# ============================================================
# PLAN VALIDATION
# ============================================================


def test_empty_plan_is_invalid(planner, plan):
    report = planner.validate(plan.plan_id)

    assert report.valid is False
    assert any(
        issue.code == "EMPTY_PLAN"
        for issue in report.issues
    )


def test_valid_plan_passes_validation(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("valid-task"),
    )

    report = planner.validate(plan.plan_id)

    assert report.valid is True
    assert report.issues == []
    assert plan.state == PlanState.VALIDATED


def test_missing_task_description_is_detected(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task(
            "missing-description",
            description="",
        ),
    )

    report = planner.validate(plan.plan_id)

    assert report.valid is False
    assert any(
        issue.code == "MISSING_DESCRIPTION"
        for issue in report.issues
    )


def test_missing_success_criteria_produces_warning(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task(
            "no-criteria",
            success_criteria=[],
        ),
    )

    report = planner.validate(plan.plan_id)

    assert report.valid is True
    assert any(
        "no success criteria" in warning
        for warning in report.warnings
    )


def test_missing_objective_criteria_produces_warning(
    planner,
):
    objective = planner.create_objective(
        objective_id="no-objective-criteria",
        title="Objective",
        description="No criteria.",
    )

    plan = planner.create_plan(
        objective,
        plan_id="no-criteria-plan",
    )

    planner.add_task(
        plan.plan_id,
        create_task("task"),
    )

    report = planner.validate(plan.plan_id)

    assert report.valid is True
    assert any(
        "Objective has no explicit success criteria"
        in warning
        for warning in report.warnings
    )


def test_unknown_dependency_is_detected(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task(
            "dependent",
            dependencies={"missing-task"},
        ),
    )

    report = planner.validate(plan.plan_id)

    assert report.valid is False
    assert any(
        issue.code == "MISSING_DEPENDENCY"
        for issue in report.issues
    )


def test_self_dependency_is_detected(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task(
            "self-dependent",
            dependencies={"self-dependent"},
        ),
    )

    report = planner.validate(plan.plan_id)

    assert report.valid is False
    assert any(
        issue.code == "SELF_DEPENDENCY"
        for issue in report.issues
    )


def test_maximum_estimated_duration_is_enforced():
    constrained_planner = HierarchicalPlanner(
        PlanningConstraints(
            max_estimated_duration=5.0
        )
    )

    objective = constrained_planner.create_objective(
        objective_id="duration-objective",
        title="Duration objective",
        description="Test duration.",
        success_criteria=["Finish within limit."],
    )

    plan = constrained_planner.create_plan(
        objective,
        plan_id="duration-plan",
    )

    constrained_planner.add_task(
        plan.plan_id,
        create_task(
            "long-task",
            estimated_duration=6.0,
        ),
    )

    report = constrained_planner.validate(plan.plan_id)

    assert report.valid is False
    assert any(
        issue.code == "DURATION_LIMIT"
        for issue in report.issues
    )


def test_validation_report_snapshot(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("snapshot-task"),
    )

    report = planner.validate(plan.plan_id)
    snapshot = report.snapshot()

    assert snapshot["valid"] is True
    assert snapshot["issues"] == []
    assert isinstance(snapshot["warnings"], list)
    assert "checked_at" in snapshot


# ============================================================
# COMPILATION
# ============================================================


def test_valid_plan_compiles(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("compile-task"),
    )

    graph = planner.compile(plan.plan_id)

    assert graph is not None
    assert plan.state == PlanState.READY
    assert planner.get_graph(plan.plan_id) is graph


def test_invalid_plan_cannot_be_compiled(planner, plan):
    with pytest.raises(PlanCompilationError):
        planner.compile(plan.plan_id)


def test_compilation_preserves_task_dependencies(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task("first"),
    )

    planner.add_task(
        plan.plan_id,
        create_task(
            "second",
            dependencies={"first"},
        ),
    )

    graph = planner.compile(plan.plan_id)

    assert graph is planner.get_graph(plan.plan_id)

    first = graph.get_task("first")
    second = graph.get_task("second")

    assert first.task_id == "first"
    assert second.task_id == "second"
    assert "first" in second.dependencies


def test_compilation_preserves_task_metadata(
    planner,
    plan,
):
    task = create_task("metadata-task")

    task.metadata = {
        "domain": "engineering",
        "component": "planner",
    }

    planner.add_task(plan.plan_id, task)

    graph = planner.compile(plan.plan_id)
    compiled = graph.get_task("metadata-task")

    assert compiled.metadata["domain"] == "engineering"
    assert compiled.metadata["component"] == "planner"
    assert compiled.metadata["description"] == task.description
    assert compiled.metadata["depth"] == 0


def test_compilation_detects_dependency_cycle(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task(
            "cycle-a",
            dependencies={"cycle-b"},
        ),
    )

    planner.add_task(
        plan.plan_id,
        create_task(
            "cycle-b",
            dependencies={"cycle-a"},
        ),
    )

    with pytest.raises(PlanCompilationError):
        planner.compile(plan.plan_id)


def test_get_graph_before_compilation_raises_error(
    planner,
    plan,
):
    with pytest.raises(PlanningError):
        planner.get_graph(plan.plan_id)


# ============================================================
# PROGRESS REPORTING
# ============================================================


def test_progress_for_empty_plan(planner, plan):
    progress = planner.progress(plan.plan_id)

    assert progress["total_tasks"] == 0
    assert progress["completed_tasks"] == 0
    assert progress["completion_ratio"] == 0.0


def test_progress_counts_pending_tasks(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("pending-a"),
    )

    planner.add_task(
        plan.plan_id,
        create_task("pending-b"),
    )

    progress = planner.progress(plan.plan_id)

    assert progress["total_tasks"] == 2
    assert progress["completed_tasks"] == 0
    assert progress["completion_ratio"] == 0.0
    assert progress["task_states"][
        TaskGraphState.PENDING.value
    ] == 2


def test_progress_counts_completed_tasks(planner, plan):
    first = create_task("completed-task")
    first.state = TaskGraphState.COMPLETED

    planner.add_task(plan.plan_id, first)

    second = create_task("pending-task")
    planner.add_task(plan.plan_id, second)

    progress = planner.progress(plan.plan_id)

    assert progress["total_tasks"] == 2
    assert progress["completed_tasks"] == 1
    assert progress["completion_ratio"] == 0.5


# ============================================================
# PARALLELISM ANALYSIS
# ============================================================


def test_parallelism_analysis_for_independent_tasks(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task("independent-a"),
    )

    planner.add_task(
        plan.plan_id,
        create_task("independent-b"),
    )

    planner.add_task(
        plan.plan_id,
        create_task("independent-c"),
    )

    planner.compile(plan.plan_id)

    analysis = planner.parallelism_analysis(
        plan.plan_id
    )

    assert analysis["layer_count"] == 1
    assert analysis["maximum_parallel_width"] == 3

    assert set(
        analysis["layers"][0]["task_ids"]
    ) == {
        "independent-a",
        "independent-b",
        "independent-c",
    }


def test_parallelism_analysis_respects_dependencies(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task("root-a"),
    )

    planner.add_task(
        plan.plan_id,
        create_task("root-b"),
    )

    planner.add_task(
        plan.plan_id,
        create_task(
            "dependent",
            dependencies={"root-a", "root-b"},
        ),
    )

    planner.compile(plan.plan_id)

    analysis = planner.parallelism_analysis(
        plan.plan_id
    )

    assert analysis["layer_count"] == 2
    assert analysis["maximum_parallel_width"] == 2

    first_layer = set(
        analysis["layers"][0]["task_ids"]
    )

    second_layer = set(
        analysis["layers"][1]["task_ids"]
    )

    assert first_layer == {"root-a", "root-b"}
    assert second_layer == {"dependent"}


def test_parallelism_analysis_requires_compilation(
    planner,
    plan,
):
    with pytest.raises(PlanningError):
        planner.parallelism_analysis(plan.plan_id)


# ============================================================
# SNAPSHOT AND INSPECTION
# ============================================================


def test_plan_snapshot_contains_objective_and_tasks(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task("snapshot-root"),
    )

    planner.add_subtask(
        plan.plan_id,
        "snapshot-root",
        task_id="snapshot-child",
        title="Snapshot child",
        description="A child task.",
    )

    snapshot = planner.snapshot(plan.plan_id)

    assert snapshot["plan_id"] == plan.plan_id
    assert snapshot["state"] == PlanState.DRAFT.value
    assert snapshot["objective"]["title"] == (
        plan.objective.title
    )

    assert len(snapshot["tasks"]) == 2


def test_snapshot_preserves_task_hierarchy(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task("root"),
    )

    planner.add_subtask(
        plan.plan_id,
        "root",
        task_id="child",
        title="Child",
        description="Child task.",
    )

    snapshot = planner.snapshot(plan.plan_id)

    tasks = {
        task["task_id"]: task
        for task in snapshot["tasks"]
    }

    assert tasks["root"]["parent_id"] is None
    assert tasks["root"]["depth"] == 0

    assert tasks["child"]["parent_id"] == "root"
    assert tasks["child"]["depth"] == 1


def test_snapshot_contains_validation_report(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task("validated-task"),
    )

    planner.validate(plan.plan_id)

    snapshot = planner.snapshot(plan.plan_id)

    assert snapshot["validation"] is not None
    assert snapshot["validation"]["valid"] is True


# ============================================================
# PLAN STATE AND REVISION
# ============================================================


def test_plan_revision_increases_after_task_addition(
    planner,
    plan,
):
    initial_revision = plan.revision

    planner.add_task(
        plan.plan_id,
        create_task("revision-task"),
    )

    assert plan.revision == initial_revision + 1


def test_validation_changes_plan_state(
    planner,
    plan,
):
    planner.add_task(
        plan.plan_id,
        create_task("state-task"),
    )

    report = planner.validate(plan.plan_id)

    assert report.valid is True
    assert plan.state == PlanState.VALIDATED


def test_cannot_modify_ready_plan(planner, plan):
    planner.add_task(
        plan.plan_id,
        create_task("ready-task"),
    )

    planner.compile(plan.plan_id)

    with pytest.raises(PlanningError):
        planner.add_task(
            plan.plan_id,
            create_task("late-task"),
        )


def test_plan_snapshot_has_timestamps(planner, plan):
    snapshot = planner.snapshot(plan.plan_id)

    assert snapshot["created_at"]
    assert snapshot["updated_at"]


# ============================================================
# INDEPENDENT PLAN MANAGEMENT
# ============================================================


def test_planner_manages_multiple_plans(planner):
    first_objective = planner.create_objective(
        objective_id="objective-a",
        title="First objective",
        description="First plan.",
    )

    second_objective = planner.create_objective(
        objective_id="objective-b",
        title="Second objective",
        description="Second plan.",
    )

    first_plan = planner.create_plan(
        first_objective,
        plan_id="plan-a",
    )

    second_plan = planner.create_plan(
        second_objective,
        plan_id="plan-b",
    )

    planner.add_task(
        first_plan.plan_id,
        create_task("task-a"),
    )

    planner.add_task(
        second_plan.plan_id,
        create_task("task-b"),
    )

    assert len(first_plan.tasks) == 1
    assert len(second_plan.tasks) == 1

    assert "task-a" in first_plan.tasks
    assert "task-b" in second_plan.tasks


def test_compiled_graphs_are_independent(planner):
    first_objective = planner.create_objective(
        objective_id="graph-objective-a",
        title="Graph A",
        description="First graph.",
        success_criteria=["Complete graph A."],
    )

    second_objective = planner.create_objective(
        objective_id="graph-objective-b",
        title="Graph B",
        description="Second graph.",
        success_criteria=["Complete graph B."],
    )

    first_plan = planner.create_plan(
        first_objective,
        plan_id="graph-plan-a",
    )

    second_plan = planner.create_plan(
        second_objective,
        plan_id="graph-plan-b",
    )

    planner.add_task(
        first_plan.plan_id,
        create_task("only-a"),
    )

    planner.add_task(
        second_plan.plan_id,
        create_task("only-b"),
    )

    first_graph = planner.compile(first_plan.plan_id)
    second_graph = planner.compile(second_plan.plan_id)

    assert first_graph is not second_graph
    assert first_graph.get_task("only-a")
    assert second_graph.get_task("only-b")


# ============================================================
# END OF TEST SUITE
# ============================================================