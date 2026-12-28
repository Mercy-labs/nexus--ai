"""Tests for the NEXUS task dependency graph."""

import pytest

from nexus.planning.dependency_graph import (
    DependencyCycleError,
    DuplicateTaskError,
    GraphTask,
    InvalidDependencyError,
    TaskDependencyGraph,
    TaskGraphState,
    UnknownTaskError,
)


def make_task(
    task_id: str,
    dependencies: set[str] | None = None,
    duration: float = 1.0,
) -> GraphTask:
    return GraphTask(
        task_id=task_id,
        name=f"Task {task_id}",
        dependencies=dependencies or set(),
        estimated_duration=duration,
    )


def build_sample_graph() -> TaskDependencyGraph:
    graph = TaskDependencyGraph()

    graph.add_tasks([
        make_task("A", duration=3),
        make_task("B", duration=2),
        make_task("C", {"A", "B"}, duration=5),
        make_task("D", {"C"}, duration=2),
        make_task("E", {"C"}, duration=4),
    ])

    return graph


class TestTaskRegistration:

    def test_add_single_task(self):
        graph = TaskDependencyGraph()
        graph.add_task(make_task("A"))

        assert graph.task_count == 1
        assert graph.get_task("A").name == "Task A"

    def test_duplicate_task_is_rejected(self):
        graph = TaskDependencyGraph()
        graph.add_task(make_task("A"))

        with pytest.raises(DuplicateTaskError):
            graph.add_task(make_task("A"))

    def test_missing_dependency_is_rejected(self):
        graph = TaskDependencyGraph()

        with pytest.raises(UnknownTaskError):
            graph.add_task(make_task("A", {"UNKNOWN"}))

        assert graph.task_count == 0

    def test_self_dependency_is_rejected(self):
        graph = TaskDependencyGraph()

        with pytest.raises(DependencyCycleError):
            graph.add_task(make_task("A", {"A"}))

        assert graph.task_count == 0

    def test_batch_registration_is_atomic(self):
        graph = TaskDependencyGraph()
        graph.add_task(make_task("EXISTING"))

        with pytest.raises(DuplicateTaskError):
            graph.add_tasks([
                make_task("A"),
                make_task("EXISTING"),
            ])

        assert graph.task_count == 1
        assert graph.get_task("EXISTING")


class TestDependencyAlgorithms:

    def test_topological_order_respects_dependencies(self):
        graph = build_sample_graph()
        order = graph.topological_order()

        positions = {
            task_id: index
            for index, task_id in enumerate(order)
        }

        assert positions["A"] < positions["C"]
        assert positions["B"] < positions["C"]
        assert positions["C"] < positions["D"]
        assert positions["C"] < positions["E"]

    def test_independent_tasks_share_execution_layer(self):
        graph = build_sample_graph()
        layers = graph.execution_layers()

        assert set(layers[0].task_ids) == {"A", "B"}
        assert set(layers[1].task_ids) == {"C"}
        assert set(layers[2].task_ids) == {"D", "E"}

    def test_critical_path_duration(self):
        graph = build_sample_graph()
        critical = graph.critical_path()

        # A -> C -> E = 3 + 5 + 4 = 12
        assert critical.estimated_duration == 12
        assert critical.task_ids == ("A", "C", "E")

    def test_empty_graph_has_empty_order(self):
        graph = TaskDependencyGraph()

        assert graph.topological_order() == ()
        assert graph.execution_layers() == ()
        assert graph.critical_path().estimated_duration == 0


class TestTaskReadiness:

    def test_root_tasks_become_ready(self):
        graph = build_sample_graph()

        ready = {
            task.task_id
            for task in graph.ready_tasks()
        }

        assert ready == {"A", "B"}

    def test_dependent_task_waits_for_prerequisites(self):
        graph = build_sample_graph()

        graph.update_state("A", TaskGraphState.READY)
        graph.update_state("A", TaskGraphState.RUNNING)
        graph.update_state("A", TaskGraphState.COMPLETED)

        ready = {
            task.task_id
            for task in graph.ready_tasks()
        }

        assert ready == {"B"}

    def test_task_becomes_ready_after_all_prerequisites(self):
        graph = build_sample_graph()

        for task_id in ("A", "B"):
            graph.update_state(
                task_id,
                TaskGraphState.READY,
            )
            graph.update_state(
                task_id,
                TaskGraphState.RUNNING,
            )
            graph.update_state(
                task_id,
                TaskGraphState.COMPLETED,
            )

        ready = {
            task.task_id
            for task in graph.ready_tasks()
        }

        assert ready == {"C"}

    def test_task_cannot_run_before_dependencies_complete(self):
        graph = build_sample_graph()

        with pytest.raises(InvalidDependencyError):
            graph.update_state(
                "C",
                TaskGraphState.READY,
            )


class TestFailurePropagation:

    def test_failed_dependency_blocks_descendants(self):
        graph = build_sample_graph()

        graph.update_state("A", TaskGraphState.READY)
        graph.update_state("A", TaskGraphState.RUNNING)
        graph.update_state("A", TaskGraphState.FAILED)

        blocked = graph.block_descendants("A")

        assert set(blocked) == {"C", "D", "E"}

    def test_failure_does_not_block_independent_tasks(self):
        graph = build_sample_graph()

        blocked = graph.block_descendants("A")

        assert "B" not in blocked

    def test_completed_task_cannot_be_reopened(self):
        graph = build_sample_graph()

        graph.update_state("A", TaskGraphState.READY)
        graph.update_state("A", TaskGraphState.RUNNING)
        graph.update_state("A", TaskGraphState.COMPLETED)

        with pytest.raises(Exception):
            graph.update_state(
                "A",
                TaskGraphState.PENDING,
            )


class TestGraphInspection:

    def test_snapshot_contains_all_tasks(self):
        graph = build_sample_graph()
        snapshot = graph.snapshot()

        assert snapshot["task_count"] == 5
        assert snapshot["edge_count"] == 5
        assert len(snapshot["tasks"]) == 5

    def test_revision_increases_after_mutation(self):
        graph = TaskDependencyGraph()
        initial_revision = graph.revision

        graph.add_task(make_task("A"))

        assert graph.revision > initial_revision

    def test_dependents_are_identified(self):
        graph = build_sample_graph()

        assert graph.dependents_of("C") == ("D", "E")
        assert graph.dependencies_of("C") == ("A", "B")