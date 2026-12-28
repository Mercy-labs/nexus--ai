"""
NEXUS Configuration Engine.

Centralised, validated configuration for:
- Runtime and environment settings.
- Model providers and inference.
- Multi-agent execution.
- Internet connectivity and retrieval.
- Persistent memory and storage.
- Sandboxed execution.
- Machine-learning workloads.
- Research and experimentation.
- Reliability, security and observability.

Configuration is loaded from environment variables and optional
configuration files. Secrets are represented separately and must
never be written into ordinary configuration snapshots.
"""

from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)


# ---------------------------------------------------------------------
# Base configuration model
# ---------------------------------------------------------------------

class NexusSettings(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        frozen=False,
        str_strip_whitespace=True,
        validate_default=True,
    )


class Environment(str, Enum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ComputeBackend(str, Enum):
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"
    REMOTE = "remote"


# ---------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------

class RuntimeSettings(NexusSettings):
    environment: Environment = Environment.DEVELOPMENT
    debug: bool = True
    service_name: str = "nexus"
    instance_id: str = "nexus-primary"

    log_level: LogLevel = LogLevel.INFO
    timezone: str = "UTC"

    worker_count: int = Field(default=4, ge=1, le=256)
    shutdown_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=600,
    )

    data_directory: Path = Path("data")
    cache_directory: Path = Path("cache")
    artifact_directory: Path = Path("artifacts")

    @model_validator(mode="after")
    def validate_environment(self) -> "RuntimeSettings":
        if self.environment == Environment.PRODUCTION and self.debug:
            raise ValueError(
                "Debug mode must be disabled in production"
            )
        return self


# ---------------------------------------------------------------------
# Model and inference configuration
# ---------------------------------------------------------------------

class ModelSettings(NexusSettings):
    default_provider: str = "local"
    default_model: str = "nexus-base"

    model_directory: Path = Path("models")
    tokenizer_directory: Path | None = None

    compute_backend: ComputeBackend = ComputeBackend.AUTO
    device_index: int = Field(default=0, ge=0)

    max_context_tokens: int = Field(
        default=8192,
        ge=256,
        le=2_000_000,
    )
    max_output_tokens: int = Field(
        default=2048,
        ge=1,
        le=500_000,
    )

    default_temperature: float = Field(
        default=0.7,
        ge=0,
        le=2,
    )
    default_top_p: float = Field(
        default=0.95,
        gt=0,
        le=1,
    )

    inference_timeout_seconds: float = Field(
        default=120,
        gt=0,
    )

    enable_streaming: bool = True
    enable_model_fallback: bool = True

    @model_validator(mode="after")
    def validate_token_limits(self) -> "ModelSettings":
        if self.max_output_tokens > self.max_context_tokens:
            raise ValueError(
                "Output token limit cannot exceed context limit"
            )
        return self


# ---------------------------------------------------------------------
# Provider credentials
# ---------------------------------------------------------------------

class ProviderCredentials(NexusSettings):
    """
    Credentials are loaded from environment variables.

    SecretStr prevents accidental disclosure in normal model
    representations. It is not a replacement for a secret manager.
    """

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    huggingface_token: SecretStr | None = None

    custom_provider_key: SecretStr | None = None
    custom_provider_endpoint: str | None = None

    @field_validator("custom_provider_endpoint")
    @classmethod
    def validate_endpoint(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        if not value.startswith(("https://", "http://")):
            raise ValueError(
                "Custom provider endpoint must use HTTP or HTTPS"
            )

        return value


# ---------------------------------------------------------------------
# Agent network configuration
# ---------------------------------------------------------------------

class AgentSettings(NexusSettings):
    max_concurrent_agents: int = Field(
        default=8,
        ge=1,
        le=512,
    )
    max_agents_per_task: int = Field(
        default=5,
        ge=1,
        le=128,
    )

    agent_timeout_seconds: float = Field(
        default=180,
        gt=0,
    )

    max_delegation_depth: int = Field(
        default=5,
        ge=0,
        le=64,
    )

    enable_agent_collaboration: bool = True
    enable_agent_debate: bool = True
    enable_specialist_routing: bool = True

    max_messages_per_agent: int = Field(
        default=100,
        ge=1,
        le=100_000,
    )


# ---------------------------------------------------------------------
# Autonomous planning and OODA configuration
# ---------------------------------------------------------------------

class PlanningSettings(NexusSettings):
    max_planning_iterations: int = Field(
        default=20,
        ge=1,
        le=100_000,
    )

    max_task_depth: int = Field(
        default=12,
        ge=1,
        le=256,
    )

    max_subtasks_per_plan: int = Field(
        default=100,
        ge=1,
        le=100_000,
    )

    max_replanning_attempts: int = Field(
        default=3,
        ge=0,
        le=100,
    )

    max_tree_search_nodes: int = Field(
        default=500,
        ge=1,
        le=10_000_000,
    )

    planning_timeout_seconds: float = Field(
        default=60,
        gt=0,
    )

    enable_reflection: bool = True
    enable_observation_verification: bool = True
    enable_adaptive_planning: bool = True


# ---------------------------------------------------------------------
# Internet and network configuration
# ---------------------------------------------------------------------

class InternetSettings(NexusSettings):
    """
    Network access policy.

    Raw connectivity is separated from autonomous browsing and
    execution permissions. Network access never implies permission
    to access private systems or bypass authentication.
    """

    enabled: bool = True

    allow_http: bool = True
    allow_https: bool = True
    allow_websockets: bool = True
    allow_api_requests: bool = True
    allow_file_downloads: bool = True

    allow_browser_automation: bool = False
    allow_arbitrary_code_execution_from_web: bool = False

    request_timeout_seconds: float = Field(
        default=30,
        gt=0,
        le=600,
    )

    max_response_bytes: int = Field(
        default=20_000_000,
        ge=1024,
    )

    max_download_bytes: int = Field(
        default=100_000_000,
        ge=1024,
    )

    max_concurrent_requests: int = Field(
        default=10,
        ge=1,
        le=1000,
    )

    requests_per_minute: int = Field(
        default=60,
        ge=1,
        le=100_000,
    )

    user_agent: str = "NEXUS-Research-System/0.1"

    verify_tls: bool = True
    follow_redirects: bool = True

    @model_validator(mode="after")
    def validate_network_permissions(self) -> "InternetSettings":
        if not self.enabled:
            self.allow_browser_automation = False
            self.allow_file_downloads = False
            self.allow_api_requests = False
            self.allow_websockets = False
        return self


# ---------------------------------------------------------------------
# Internet intelligence and retrieval
# ---------------------------------------------------------------------

class RetrievalSettings(NexusSettings):
    enabled: bool = True

    max_search_results: int = Field(
        default=20,
        ge=1,
        le=1000,
    )

    max_documents_per_research_task: int = Field(
        default=100,
        ge=1,
        le=100_000,
    )

    max_document_characters: int = Field(
        default=200_000,
        ge=1000,
    )

    minimum_source_quality: float = Field(
        default=0.4,
        ge=0,
        le=1,
    )

    require_source_tracking: bool = True
    enable_cross_source_verification: bool = True
    enable_duplicate_detection: bool = True

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=4096,
    )


# ---------------------------------------------------------------------
# Persistent memory configuration
# ---------------------------------------------------------------------

class MemorySettings(NexusSettings):
    enabled: bool = True

    backend: Literal[
        "sqlite",
        "postgresql",
        "memory",
    ] = "sqlite"

    database_url: str | None = None

    working_memory_limit: int = Field(
        default=32_000,
        ge=256,
    )

    episodic_memory_enabled: bool = True
    semantic_memory_enabled: bool = True
    procedural_memory_enabled: bool = True
    research_memory_enabled: bool = True

    enable_vector_search: bool = True
    enable_graph_memory: bool = True

    memory_retention_days: int = Field(
        default=365,
        ge=1,
    )

    archive_interval_hours: int = Field(
        default=24,
        ge=1,
        le=8760,
    )


# ---------------------------------------------------------------------
# Storage and database configuration
# ---------------------------------------------------------------------

class StorageSettings(NexusSettings):
    database_url: str = "sqlite:///data/nexus.db"

    pool_size: int = Field(
        default=10,
        ge=1,
        le=1000,
    )

    max_overflow: int = Field(
        default=20,
        ge=0,
        le=1000,
    )

    connection_timeout_seconds: float = Field(
        default=30,
        gt=0,
    )

    redis_url: str | None = None
    object_storage_endpoint: str | None = None

    enable_database_migrations: bool = True
    enable_artifact_checksums: bool = True


# ---------------------------------------------------------------------
# Sandboxed execution configuration
# ---------------------------------------------------------------------

class SandboxSettings(NexusSettings):
    enabled: bool = True

    backend: Literal[
        "docker",
        "remote",
        "disabled",
    ] = "docker"

    default_timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=86_400,
    )

    max_execution_seconds: int = Field(
        default=900,
        ge=1,
        le=86_400,
    )

    memory_limit_mb: int = Field(
        default=2048,
        ge=128,
        le=1_048_576,
    )

    cpu_limit: float = Field(
        default=2.0,
        gt=0,
        le=1024,
    )

    network_enabled: bool = False
    host_filesystem_access: bool = False
    privileged_containers: bool = False

    require_execution_audit: bool = True

    @model_validator(mode="after")
    def validate_sandbox(self) -> "SandboxSettings":
        if self.default_timeout_seconds > self.max_execution_seconds:
            raise ValueError(
                "Default timeout exceeds maximum execution duration"
            )

        if self.privileged_containers:
            raise ValueError(
                "Privileged containers are prohibited by default"
            )

        return self


# ---------------------------------------------------------------------
# Machine-learning laboratory
# ---------------------------------------------------------------------

class MachineLearningSettings(NexusSettings):
    enabled: bool = True

    backend: str = "pytorch"

    training_batch_size: int = Field(
        default=8,
        ge=1,
        le=65_536,
    )

    evaluation_batch_size: int = Field(
        default=16,
        ge=1,
        le=65_536,
    )

    learning_rate: float = Field(
        default=0.0001,
        gt=0,
        le=1,
    )

    maximum_training_steps: int = Field(
        default=100_000,
        ge=1,
    )

    checkpoint_interval: int = Field(
        default=1000,
        ge=1,
    )

    enable_mixed_precision: bool = True
    enable_gradient_accumulation: bool = True
    enable_parameter_efficient_finetuning: bool = True

    enable_experiment_tracking: bool = True


# ---------------------------------------------------------------------
# Research and experimentation
# ---------------------------------------------------------------------

class ResearchSettings(NexusSettings):
    enabled: bool = True

    max_parallel_experiments: int = Field(
        default=4,
        ge=1,
        le=1024,
    )

    experiment_timeout_seconds: int = Field(
        default=3600,
        ge=1,
    )

    require_reproducibility_metadata: bool = True
    require_baseline_comparison: bool = True
    require_result_verification: bool = True

    random_seed: int = 42

    maximum_research_iterations: int = Field(
        default=100,
        ge=1,
        le=1_000_000,
    )


# ---------------------------------------------------------------------
# Controlled evolution
# ---------------------------------------------------------------------

class EvolutionSettings(NexusSettings):
    enabled: bool = False

    require_human_approval: bool = True
    require_test_suite: bool = True
    require_security_review: bool = True

    maximum_candidate_versions: int = Field(
        default=5,
        ge=1,
        le=1000,
    )

    automatic_rollback: bool = True
    preserve_previous_versions: bool = True

    allow_self_modification: bool = False
    allow_production_deployment: bool = False


# ---------------------------------------------------------------------
# Reliability and observability
# ---------------------------------------------------------------------

class ReliabilitySettings(NexusSettings):
    max_retry_attempts: int = Field(
        default=4,
        ge=1,
        le=100,
    )

    retry_initial_delay_seconds: float = Field(
        default=1,
        ge=0,
    )

    retry_maximum_delay_seconds: float = Field(
        default=60,
        gt=0,
    )

    circuit_breaker_enabled: bool = True
    health_checks_enabled: bool = True

    enable_checkpoint_recovery: bool = True
    enable_task_resumption: bool = True


class ObservabilitySettings(NexusSettings):
    enabled: bool = True

    log_level: LogLevel = LogLevel.INFO

    structured_logging: bool = True
    tracing_enabled: bool = True
    metrics_enabled: bool = True

    export_endpoint: str | None = None

    capture_model_inputs: bool = False
    capture_model_outputs: bool = False

    redact_secrets: bool = True


# ---------------------------------------------------------------------
# Top-level application settings
# ---------------------------------------------------------------------

class NexusConfig(NexusSettings):
    """
    Complete NEXUS configuration tree.

    Each subsystem receives its own validated settings object.
    """

    runtime: RuntimeSettings = Field(
        default_factory=RuntimeSettings
    )
    models: ModelSettings = Field(
        default_factory=ModelSettings
    )
    credentials: ProviderCredentials = Field(
        default_factory=ProviderCredentials
    )
    agents: AgentSettings = Field(
        default_factory=AgentSettings
    )
    planning: PlanningSettings = Field(
        default_factory=PlanningSettings
    )
    internet: InternetSettings = Field(
        default_factory=InternetSettings
    )
    retrieval: RetrievalSettings = Field(
        default_factory=RetrievalSettings
    )
    memory: MemorySettings = Field(
        default_factory=MemorySettings
    )
    storage: StorageSettings = Field(
        default_factory=StorageSettings
    )
    sandbox: SandboxSettings = Field(
        default_factory=SandboxSettings
    )
    machine_learning: MachineLearningSettings = Field(
        default_factory=MachineLearningSettings
    )
    research: ResearchSettings = Field(
        default_factory=ResearchSettings
    )
    evolution: EvolutionSettings = Field(
        default_factory=EvolutionSettings
    )
    reliability: ReliabilitySettings = Field(
        default_factory=ReliabilitySettings
    )
    observability: ObservabilitySettings = Field(
        default_factory=ObservabilitySettings
    )

    @model_validator(mode="after")
    def validate_global_configuration(self) -> "NexusConfig":
        if self.runtime.environment == Environment.PRODUCTION:
            if not self.observability.redact_secrets:
                raise ValueError(
                    "Secret redaction must be enabled in production"
                )

            if self.evolution.allow_production_deployment:
                if self.evolution.require_human_approval is False:
                    raise ValueError(
                        "Production evolution requires human approval"
                    )

        if self.memory.backend == "postgresql":
            if not self.memory.database_url:
                raise ValueError(
                    "PostgreSQL memory requires a database URL"
                )

        if self.internet.enabled is False:
            if self.retrieval.enabled:
                raise ValueError(
                    "Retrieval cannot be enabled while Internet access "
                    "is disabled in this configuration"
                )

        return self

    def public_snapshot(self) -> dict[str, Any]:
        """
        Return a configuration snapshot without credentials.

        Secret fields are deliberately excluded rather than exposed
        as masked strings.
        """
        snapshot = self.model_dump(
            mode="json",
            exclude={"credentials"},
        )

        return snapshot


# ---------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------

def load_json_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file."""

    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file does not exist: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "The root of a NEXUS configuration file must be an object"
        )

    return data


def load_environment_config(
    prefix: str = "NEXUS_",
) -> dict[str, Any]:
    """
    Load explicitly mapped environment variables.

    Nested values are represented with double underscores.

    Example:
        NEXUS_RUNTIME__ENVIRONMENT=production
        NEXUS_MODELS__DEFAULT_MODEL=my-model
    """

    mapping: dict[str, tuple[str, str]] = {
        "RUNTIME__ENVIRONMENT": ("runtime", "environment"),
        "RUNTIME__DEBUG": ("runtime", "debug"),
        "RUNTIME__LOG_LEVEL": ("runtime", "log_level"),
        "RUNTIME__WORKER_COUNT": ("runtime", "worker_count"),
        "MODELS__DEFAULT_PROVIDER": ("models", "default_provider"),
        "MODELS__DEFAULT_MODEL": ("models", "default_model"),
        "MODELS__COMPUTE_BACKEND": ("models", "compute_backend"),
        "INTERNET__ENABLED": ("internet", "enabled"),
        "INTERNET__ALLOW_BROWSER_AUTOMATION": (
            "internet",
            "allow_browser_automation",
        ),
        "INTERNET__REQUEST_TIMEOUT_SECONDS": (
            "internet",
            "request_timeout_seconds",
        ),
        "AGENTS__MAX_CONCURRENT_AGENTS": (
            "agents",
            "max_concurrent_agents",
        ),
        "PLANNING__MAX_PLANNING_ITERATIONS": (
            "planning",
            "max_planning_iterations",
        ),
        "MEMORY__BACKEND": ("memory", "backend"),
        "MEMORY__DATABASE_URL": ("memory", "database_url"),
        "STORAGE__DATABASE_URL": ("storage", "database_url"),
        "SANDBOX__BACKEND": ("sandbox", "backend"),
        "SANDBOX__MEMORY_LIMIT_MB": (
            "sandbox",
            "memory_limit_mb",
        ),
        "EVOLUTION__ENABLED": ("evolution", "enabled"),
        "EVOLUTION__REQUIRE_HUMAN_APPROVAL": (
            "evolution",
            "require_human_approval",
        ),
        "OBSERVABILITY__LOG_LEVEL": (
            "observability",
            "log_level",
        ),
        "CREDENTIALS__OPENAI_API_KEY": (
            "credentials",
            "openai_api_key",
        ),
        "CREDENTIALS__ANTHROPIC_API_KEY": (
            "credentials",
            "anthropic_api_key",
        ),
        "CREDENTIALS__HUGGINGFACE_TOKEN": (
            "credentials",
            "huggingface_token",
        ),
    }

    result: dict[str, Any] = {}

    for suffix, (section, key) in mapping.items():
        value = os.getenv(prefix + suffix)

        if value is None:
            continue

        result.setdefault(section, {})[key] = value

    return result


def deep_merge(
    base: dict[str, Any],
    override: dict[str, Any],
) -> dict[str, Any]:
    """
    Recursively merge configuration dictionaries.

    The original dictionaries are not mutated.
    """

    merged = dict(base)

    for key, value in override.items():
        existing = merged.get(key)

        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = deep_merge(existing, value)
        else:
            merged[key] = value

    return merged


def load_config(
    config_path: str | Path | None = None,
    *,
    environment_prefix: str = "NEXUS_",
    overrides: dict[str, Any] | None = None,
) -> NexusConfig:
    """
    Build the final configuration.

    Precedence:
        1. Default values.
        2. JSON configuration file.
        3. Environment variables.
        4. Explicit runtime overrides.

    Pydantic validates the complete result before it is returned.
    """

    data: dict[str, Any] = {}

    if config_path is not None:
        data = load_json_config(config_path)

    data = deep_merge(
        data,
        load_environment_config(environment_prefix),
    )

    if overrides:
        data = deep_merge(data, overrides)

    return NexusConfig.model_validate(data)


def save_config_template(
    path: str | Path,
    *,
    config: NexusConfig | None = None,
) -> Path:
    """
    Save a public configuration template.

    Credentials are excluded from the generated file.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    active_config = config or NexusConfig()

    target.write_text(
        json.dumps(
            active_config.public_snapshot(),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return target


__all__ = [
    "Environment",
    "LogLevel",
    "ComputeBackend",
    "RuntimeSettings",
    "ModelSettings",
    "ProviderCredentials",
    "AgentSettings",
    "PlanningSettings",
    "InternetSettings",
    "RetrievalSettings",
    "MemorySettings",
    "StorageSettings",
    "SandboxSettings",
    "MachineLearningSettings",
    "ResearchSettings",
    "EvolutionSettings",
    "ReliabilitySettings",
    "ObservabilitySettings",
    "NexusConfig",
    "load_json_config",
    "load_environment_config",
    "deep_merge",
    "load_config",
    "save_config_template",
]