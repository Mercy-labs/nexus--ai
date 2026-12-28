"""
NEXUS Core Contracts
====================

Canonical data contracts shared across the NEXUS architecture.

Every subsystem should exchange validated, versioned data rather
than relying on loosely structured dictionaries.

These contracts establish the common language of the platform.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


CONTRACT_VERSION = "0.1.0"


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


# ============================================================
# BASE CONTRACT
# ============================================================


class NexusContract(BaseModel):
    """Base class for all validated NEXUS data contracts."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=True,
        arbitrary_types_allowed=False,
    )

    contract_version: str = CONTRACT_VERSION
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamps must include timezone information.")
        return value


# ============================================================
# SYSTEM ENUMERATIONS
# ============================================================


class SystemStatus(str, Enum):
    INITIALISING = "initialising"
    READY = "ready"
    RUNNING = "running"
    DEGRADED = "degraded"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class TaskStatus(str, Enum):
    CREATED = "created"
    QUEUED = "queued"
    PLANNING = "planning"
    RUNNING = "running"
    BLOCKED = "blocked"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(int, Enum):
    BACKGROUND = 1
    LOW = 2
    NORMAL = 3
    HIGH = 4
    CRITICAL = 5


class AgentStatus(str, Enum):
    REGISTERED = "registered"
    AVAILABLE = "available"
    BUSY = "busy"
    PAUSED = "paused"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class AgentRole(str, Enum):
    GENERAL = "general"
    RESEARCHER = "researcher"
    MATHEMATICIAN = "mathematician"
    PROGRAMMER = "programmer"
    ENGINEER = "engineer"
    DATA_ANALYST = "data_analyst"
    ML_RESEARCHER = "ml_researcher"
    PLANNER = "planner"
    EXPERIMENTER = "experimenter"
    VERIFIER = "verifier"
    SECURITY_REVIEWER = "security_reviewer"


class ModelType(str, Enum):
    LANGUAGE = "language"
    VISION = "vision"
    AUDIO = "audio"
    MULTIMODAL = "multimodal"
    EMBEDDING = "embedding"
    CLASSIFICATION = "classification"
    REINFORCEMENT_LEARNING = "reinforcement_learning"
    CUSTOM = "custom"


class ModelProvider(str, Enum):
    LOCAL = "local"
    HOSTED = "hosted"
    EXPERIMENTAL = "experimental"
    NEXUS = "nexus"
    CUSTOM = "custom"


class ExperimentStatus(str, Enum):
    DESIGNED = "designed"
    VALIDATING = "validating"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


class EvidenceType(str, Enum):
    DOCUMENT = "document"
    DATASET = "dataset"
    EXPERIMENT = "experiment"
    BENCHMARK = "benchmark"
    SOURCE_CODE = "source_code"
    OBSERVATION = "observation"
    COMPUTED_RESULT = "computed_result"
    HUMAN_REVIEW = "human_review"


class VerificationStatus(str, Enum):
    UNVERIFIED = "unverified"
    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


class EventSeverity(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


# ============================================================
# RESOURCE REQUIREMENTS
# ============================================================


class ResourceRequirements(NexusContract):
    """Declared resource requirements for a task or experiment."""

    cpu_cores: float | None = Field(default=None, gt=0)
    memory_mb: int | None = Field(default=None, gt=0)
    gpu_count: int = Field(default=0, ge=0)
    gpu_memory_mb: int | None = Field(default=None, gt=0)
    storage_mb: int | None = Field(default=None, gt=0)
    timeout_seconds: int = Field(default=300, gt=0)
    network_required: bool = False
    internet_access_required: bool = False


# ============================================================
# AGENT CONTRACTS
# ============================================================


class AgentCapability(NexusContract):
    """A capability advertised by an agent."""

    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    version: str = "0.1.0"
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)


class AgentDescriptor(NexusContract):
    """Identity and operational information for an agent."""

    agent_id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=1, max_length=128)
    role: AgentRole = AgentRole.GENERAL
    description: str = ""
    status: AgentStatus = AgentStatus.REGISTERED
    capabilities: list[AgentCapability] = Field(default_factory=list)
    supported_protocols: list[str] = Field(default_factory=list)
    model_ids: list[UUID] = Field(default_factory=list)
    max_concurrent_tasks: int = Field(default=1, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# MODEL CONTRACTS
# ============================================================


class ModelDescriptor(NexusContract):
    """Provider-independent description of an AI model."""

    model_id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=1, max_length=256)
    provider: ModelProvider
    model_type: ModelType
    architecture: str | None = None
    version: str = "unknown"
    parameter_count: int | None = Field(default=None, gt=0)
    context_length: int | None = Field(default=None, gt=0)
    supported_modalities: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# TASK AND PLANNING CONTRACTS
# ============================================================


class TaskDependency(NexusContract):
    """Dependency relationship between two tasks."""

    predecessor_id: UUID
    dependent_id: UUID
    required: bool = True


class TaskDefinition(NexusContract):
    """Canonical representation of an executable objective."""

    task_id: UUID = Field(default_factory=uuid4)
    parent_task_id: UUID | None = None

    title: str = Field(min_length=1, max_length=512)
    objective: str = Field(min_length=1)
    instructions: str = ""

    status: TaskStatus = TaskStatus.CREATED
    priority: TaskPriority = TaskPriority.NORMAL

    assigned_agent_id: UUID | None = None
    preferred_model_id: UUID | None = None

    dependencies: list[TaskDependency] = Field(default_factory=list)

    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_outputs: dict[str, Any] = Field(default_factory=dict)

    resource_requirements: ResourceRequirements = Field(
        default_factory=ResourceRequirements
    )

    completion_criteria: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    deadline: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("deadline", "started_at", "completed_at")
    @classmethod
    def validate_optional_timestamps(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError("Timestamps must include timezone information.")
        return value


class TaskResult(NexusContract):
    """Result produced by an executed task."""

    result_id: UUID = Field(default_factory=uuid4)
    task_id: UUID

    status: TaskStatus
    output: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""

    artifacts: list[UUID] = Field(default_factory=list)
    evidence_ids: list[UUID] = Field(default_factory=list)

    execution_time_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    error_type: str | None = None
    error_message: str | None = None

    verification_status: VerificationStatus = (
        VerificationStatus.UNVERIFIED
    )


# ============================================================
# EXECUTION CONTRACTS
# ============================================================


class ExecutionRecord(NexusContract):
    """Auditable record of an execution attempt."""

    execution_id: UUID = Field(default_factory=uuid4)
    task_id: UUID

    agent_id: UUID | None = None
    model_id: UUID | None = None

    status: TaskStatus = TaskStatus.QUEUED

    environment_id: str | None = None
    command_reference: str | None = None

    started_at: datetime | None = None
    finished_at: datetime | None = None

    exit_code: int | None = None
    stdout_reference: str | None = None
    stderr_reference: str | None = None

    resource_usage: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# RESEARCH AND EXPERIMENT CONTRACTS
# ============================================================


class ResearchHypothesis(NexusContract):
    """A testable research proposition."""

    hypothesis_id: UUID = Field(default_factory=uuid4)

    title: str = Field(min_length=1, max_length=512)
    statement: str = Field(min_length=1)

    research_question: str = ""
    rationale: str = ""

    assumptions: list[str] = Field(default_factory=list)
    predicted_outcomes: list[str] = Field(default_factory=list)

    measurable_metrics: list[str] = Field(default_factory=list)
    status: str = "proposed"

    supporting_evidence: list[UUID] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExperimentDefinition(NexusContract):
    """Reproducible description of an experiment."""

    experiment_id: UUID = Field(default_factory=uuid4)

    name: str = Field(min_length=1, max_length=256)
    description: str = ""

    hypothesis_id: UUID | None = None
    status: ExperimentStatus = ExperimentStatus.DESIGNED

    parameters: dict[str, Any] = Field(default_factory=dict)
    dataset_references: list[UUID] = Field(default_factory=list)

    model_id: UUID | None = None
    random_seed: int | None = None

    resource_requirements: ResourceRequirements = Field(
        default_factory=ResourceRequirements
    )

    evaluation_metrics: list[str] = Field(default_factory=list)
    results: dict[str, Any] = Field(default_factory=dict)

    code_revision: str | None = None
    environment_fingerprint: str | None = None


# ============================================================
# EVIDENCE AND PROVENANCE
# ============================================================


class EvidenceRecord(NexusContract):
    """A source or result supporting a claim."""

    evidence_id: UUID = Field(default_factory=uuid4)

    evidence_type: EvidenceType
    title: str = Field(min_length=1, max_length=512)

    description: str = ""
    source_uri: str | None = None

    content_hash: str | None = None
    source_author: str | None = None
    publication_date: datetime | None = None
    retrieved_at: datetime = Field(default_factory=utc_now)

    verification_status: VerificationStatus = (
        VerificationStatus.UNVERIFIED
    )

    confidence: float | None = Field(default=None, ge=0, le=1)

    related_task_ids: list[UUID] = Field(default_factory=list)
    related_experiment_ids: list[UUID] = Field(default_factory=list)

    provenance: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# ARTIFACT CONTRACTS
# ============================================================


class ArtifactDescriptor(NexusContract):
    """Reference to a generated or acquired artifact."""

    artifact_id: UUID = Field(default_factory=uuid4)

    name: str = Field(min_length=1, max_length=512)
    artifact_type: str

    storage_uri: str
    media_type: str | None = None

    size_bytes: int | None = Field(default=None, ge=0)
    checksum: str | None = None

    producer_task_id: UUID | None = None
    producer_experiment_id: UUID | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================
# SYSTEM EVENTS
# ============================================================


class SystemEvent(NexusContract):
    """Structured event emitted by a NEXUS subsystem."""

    event_id: UUID = Field(default_factory=uuid4)

    event_type: str = Field(min_length=1, max_length=256)
    source: str = Field(min_length=1, max_length=256)

    severity: EventSeverity = EventSeverity.INFO

    correlation_id: UUID | None = None
    causation_id: UUID | None = None

    entity_id: UUID | None = None
    payload: dict[str, Any] = Field(default_factory=dict)

    occurred_at: datetime = Field(default_factory=utc_now)


# ============================================================
# VERIFICATION CONTRACTS
# ============================================================


class VerificationResult(NexusContract):
    """Independent verification outcome."""

    verification_id: UUID = Field(default_factory=uuid4)

    subject_id: UUID
    verifier_agent_id: UUID | None = None

    status: VerificationStatus = VerificationStatus.PENDING

    checks_performed: list[str] = Field(default_factory=list)
    passed_checks: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)

    findings: list[str] = Field(default_factory=list)
    evidence_ids: list[UUID] = Field(default_factory=list)

    confidence: float | None = Field(default=None, ge=0, le=1)
    verified_at: datetime | None = None


# ============================================================
# SERIALISATION HELPERS
# ============================================================


def contract_to_dict(contract: NexusContract) -> dict[str, Any]:
    """Serialise a contract into JSON-compatible Python data."""
    return contract.model_dump(mode="json")


def contract_to_json(
    contract: NexusContract,
    *,
    indent: int = 2,
) -> str:
    """Serialise a contract into JSON."""
    return contract.model_dump_json(indent=indent)


def contract_from_dict(
    contract_type: type[NexusContract],
    data: dict[str, Any],
) -> NexusContract:
    """Validate and reconstruct a contract from dictionary data."""
    return contract_type.model_validate(data)


def contract_from_json(
    contract_type: type[NexusContract],
    data: str,
) -> NexusContract:
    """Validate and reconstruct a contract from JSON."""
    return contract_type.model_validate_json(data)