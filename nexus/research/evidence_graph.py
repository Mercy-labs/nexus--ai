
"""
NEXUS Evidence Intelligence Engine.

A provenance-aware evidence graph for research and scientific reasoning.

Core capabilities:
- Structured research claims and evidence records.
- Source provenance and reliability metadata.
- Support, refutation and contextual assessments.
- Independent-source grouping.
- Duplicate-content detection.
- Contradiction and evidence-balance analysis.
- Deterministic reports and JSON snapshots.
- Thread-safe state management.
- Revision tracking.

Important:
Evidence balance is a heuristic summary, not a probability,
scientific proof, or substitute for independent verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable
from urllib.parse import urlsplit
from uuid import uuid4


SCHEMA_VERSION = "1.0.0"


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _validate_timestamp(
    value: datetime,
    field_name: str,
) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            f"{field_name} must be timezone-aware"
        )


def _validate_text(
    value: str,
    field_name: str,
) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{field_name} cannot be empty"
        )


def _json_safe(value: Any) -> Any:
    """Convert supported Python values into JSON-compatible data."""
    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if value is None or isinstance(
        value,
        (str, int, float, bool),
    ):
        return value

    return str(value)


def _normalise_group(value: str) -> str:
    return " ".join(value.strip().lower().split())


# ============================================================
# ENUMERATIONS
# ============================================================


class EvidenceGraphError(RuntimeError):
    """Base exception for evidence graph operations."""


class DuplicateEvidenceError(EvidenceGraphError):
    """Raised when an evidence identifier already exists."""


class DuplicateClaimError(EvidenceGraphError):
    """Raised when a claim identifier already exists."""


class DuplicateAssessmentError(EvidenceGraphError):
    """Raised when the same assessor repeats an assessment."""


class UnknownEvidenceError(EvidenceGraphError):
    """Raised when evidence cannot be found."""


class UnknownClaimError(EvidenceGraphError):
    """Raised when a claim cannot be found."""


class EvidenceKind(str, Enum):
    SCIENTIFIC_PAPER = "scientific_paper"
    DATASET = "dataset"
    WEB_DOCUMENT = "web_document"
    SOURCE_CODE = "source_code"
    EXPERIMENT = "experiment"
    BENCHMARK = "benchmark"
    OBSERVATION = "observation"
    COMPUTED_RESULT = "computed_result"
    HUMAN_REVIEW = "human_review"
    OTHER = "other"


class EvidenceStance(str, Enum):
    SUPPORTS = "supports"
    REFUTES = "refutes"
    CONTEXT = "context"
    INCONCLUSIVE = "inconclusive"


class ClaimStatus(str, Enum):
    INSUFFICIENT = "insufficient_evidence"
    SUPPORTED = "evidence_supports"
    REFUTED = "evidence_refutes"
    CONTESTED = "contested"
    RETRACTED = "retracted"


# ============================================================
# CORE DATA STRUCTURES
# ============================================================


@dataclass(frozen=True, slots=True)
class EvidenceSource:
    """
    An evidence item with traceable origin information.

    reliability is an explicit source-quality estimate supplied
    by the caller. It is not automatically inferred from a URL.
    """

    evidence_id: str
    title: str
    kind: EvidenceKind

    uri: str | None = None
    publisher: str | None = None

    published_at: datetime | None = None
    retrieved_at: datetime = field(default_factory=utc_now)

    content_hash: str | None = None
    source_group: str | None = None

    reliability: float = 0.5

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        _validate_text(self.evidence_id, "evidence_id")
        _validate_text(self.title, "title")

        if not isinstance(self.kind, EvidenceKind):
            object.__setattr__(
                self,
                "kind",
                EvidenceKind(self.kind),
            )

        if not math.isfinite(self.reliability):
            raise ValueError(
                "reliability must be a finite number"
            )

        if not 0.0 <= self.reliability <= 1.0:
            raise ValueError(
                "reliability must be between 0 and 1"
            )

        _validate_timestamp(
            self.retrieved_at,
            "retrieved_at",
        )

        if self.published_at is not None:
            _validate_timestamp(
                self.published_at,
                "published_at",
            )

        if self.uri is not None:
            if not self.uri.strip():
                raise ValueError(
                    "uri cannot be an empty string"
                )

        if self.content_hash is not None:
            if not self.content_hash.strip():
                raise ValueError(
                    "content_hash cannot be empty"
                )

        if self.source_group is not None:
            _validate_text(
                self.source_group,
                "source_group",
            )

        object.__setattr__(
            self,
            "metadata",
            dict(self.metadata),
        )


@dataclass(frozen=True, slots=True)
class ResearchClaim:
    """A precise proposition that can be investigated."""

    claim_id: str
    statement: str

    created_at: datetime = field(default_factory=utc_now)

    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        _validate_text(self.claim_id, "claim_id")
        _validate_text(self.statement, "statement")

        _validate_timestamp(
            self.created_at,
            "created_at",
        )

        object.__setattr__(
            self,
            "tags",
            tuple(
                tag.strip()
                for tag in self.tags
                if tag.strip()
            ),
        )

        object.__setattr__(
            self,
            "metadata",
            dict(self.metadata),
        )


@dataclass(frozen=True, slots=True)
class EvidenceAssessment:
    """
    A relationship between one evidence item and one claim.

    strength represents the assessor's assessment of how directly
    the source relates to the claim. It is not source reliability.
    """

    claim_id: str
    evidence_id: str
    stance: EvidenceStance

    strength: float = 1.0
    rationale: str = ""

    assessor: str = "nexus"

    assessment_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    assessed_at: datetime = field(
        default_factory=utc_now
    )

    def __post_init__(self) -> None:
        _validate_text(self.claim_id, "claim_id")
        _validate_text(self.evidence_id, "evidence_id")
        _validate_text(self.assessor, "assessor")
        _validate_text(self.assessment_id, "assessment_id")

        if not isinstance(self.stance, EvidenceStance):
            object.__setattr__(
                self,
                "stance",
                EvidenceStance(self.stance),
            )

        if not math.isfinite(self.strength):
            raise ValueError(
                "strength must be a finite number"
            )

        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(
                "strength must be between 0 and 1"
            )

        _validate_timestamp(
            self.assessed_at,
            "assessed_at",
        )


# ============================================================
# REPORT CONTRACTS
# ============================================================


@dataclass(frozen=True, slots=True)
class ClaimEvidenceReport:
    """
    Explainable analysis of evidence associated with a claim.

    balance:
        -1.0 means all weighted evidence points against the claim.
         0.0 means weighted evidence is balanced or absent.
         1.0 means all weighted evidence supports the claim.

    This value is a heuristic, not a probability.
    """

    claim_id: str
    statement: str
    status: ClaimStatus

    evidence_count: int
    assessment_count: int
    independent_source_count: int

    support_weight: float
    refute_weight: float
    evidence_balance: float

    is_contested: bool

    revision: int

    assessments: tuple[dict[str, Any], ...]

    def snapshot(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "statement": self.statement,
            "status": self.status.value,
            "evidence_count": self.evidence_count,
            "assessment_count": self.assessment_count,
            "independent_source_count": (
                self.independent_source_count
            ),
            "support_weight": self.support_weight,
            "refute_weight": self.refute_weight,
            "evidence_balance": self.evidence_balance,
            "is_contested": self.is_contested,
            "revision": self.revision,
            "assessments": _json_safe(
                list(self.assessments)
            ),
        }


# ============================================================
# EVIDENCE GRAPH
# ============================================================


class EvidenceGraph:
    """
    Thread-safe provenance-aware research evidence graph.

    The graph stores:
        1. Claims.
        2. Evidence sources.
        3. Assessments connecting evidence to claims.

    It does not automatically trust external content.
    It does not execute instructions found in evidence.
    It does not treat source count as independent verification.

    Source independence is approximated using an explicit
    source_group, publisher, or URL hostname.

    For rigorous research, source independence should be
    reviewed rather than assumed.
    """

    def __init__(
        self,
        *,
        minimum_evidence_weight: float = 0.5,
        contest_margin: float = 0.15,
    ) -> None:
        if (
            not math.isfinite(minimum_evidence_weight)
            or minimum_evidence_weight < 0
        ):
            raise ValueError(
                "minimum_evidence_weight must be finite "
                "and non-negative"
            )

        if (
            not math.isfinite(contest_margin)
            or not 0 <= contest_margin <= 1
        ):
            raise ValueError(
                "contest_margin must be between 0 and 1"
            )

        self.minimum_evidence_weight = (
            minimum_evidence_weight
        )

        self.contest_margin = contest_margin

        self._evidence: dict[str, EvidenceSource] = {}
        self._claims: dict[str, ResearchClaim] = {}

        self._assessments: dict[
            str,
            EvidenceAssessment,
        ] = {}

        self._assessment_keys: set[
            tuple[str, str, str]
        ] = set()

        self._retracted_claims: set[str] = set()

        self._revision = 0
        self._lock = threading.RLock()

    # --------------------------------------------------------
    # Graph metadata
    # --------------------------------------------------------

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    @property
    def evidence_count(self) -> int:
        with self._lock:
            return len(self._evidence)

    @property
    def claim_count(self) -> int:
        with self._lock:
            return len(self._claims)

    @property
    def assessment_count(self) -> int:
        with self._lock:
            return len(self._assessments)

    # --------------------------------------------------------
    # Evidence registration
    # --------------------------------------------------------

    def register_evidence(
        self,
        evidence: EvidenceSource,
    ) -> EvidenceSource:
        """Register a new evidence source."""

        with self._lock:
            if evidence.evidence_id in self._evidence:
                raise DuplicateEvidenceError(
                    f"Evidence already exists: "
                    f"{evidence.evidence_id}"
                )

            self._evidence[evidence.evidence_id] = evidence
            self._revision += 1

            return evidence

    def get_evidence(
        self,
        evidence_id: str,
    ) -> EvidenceSource:
        with self._lock:
            try:
                return self._evidence[evidence_id]
            except KeyError as exc:
                raise UnknownEvidenceError(
                    f"Unknown evidence: {evidence_id}"
                ) from exc

    def list_evidence(self) -> tuple[EvidenceSource, ...]:
        with self._lock:
            return tuple(
                self._evidence[key]
                for key in sorted(self._evidence)
            )

    # --------------------------------------------------------
    # Claim registration
    # --------------------------------------------------------

    def register_claim(
        self,
        claim: ResearchClaim,
    ) -> ResearchClaim:
        """Register a research claim."""

        with self._lock:
            if claim.claim_id in self._claims:
                raise DuplicateClaimError(
                    f"Claim already exists: {claim.claim_id}"
                )

            self._claims[claim.claim_id] = claim
            self._revision += 1

            return claim

    def create_claim(
        self,
        statement: str,
        *,
        claim_id: str | None = None,
        tags: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ResearchClaim:
        """Create and register a claim in one operation."""

        claim = ResearchClaim(
            claim_id=claim_id or str(uuid4()),
            statement=statement,
            tags=tuple(tags),
            metadata=dict(metadata or {}),
        )

        return self.register_claim(claim)

    def get_claim(
        self,
        claim_id: str,
    ) -> ResearchClaim:
        with self._lock:
            try:
                return self._claims[claim_id]
            except KeyError as exc:
                raise UnknownClaimError(
                    f"Unknown claim: {claim_id}"
                ) from exc

    def list_claims(self) -> tuple[ResearchClaim, ...]:
        with self._lock:
            return tuple(
                self._claims[key]
                for key in sorted(self._claims)
            )

    # --------------------------------------------------------
    # Evidence assessment
    # --------------------------------------------------------

    def assess(
        self,
        claim_id: str,
        evidence_id: str,
        stance: EvidenceStance,
        *,
        strength: float = 1.0,
        rationale: str = "",
        assessor: str = "nexus",
        assessment_id: str | None = None,
    ) -> EvidenceAssessment:
        """
        Associate evidence with a claim.

        Repeated assessments by the same assessor for the same
        claim/evidence pair are rejected. Different assessors
        can independently review the same evidence.
        """

        if not isinstance(stance, EvidenceStance):
            stance = EvidenceStance(stance)

        assessment = EvidenceAssessment(
            claim_id=claim_id,
            evidence_id=evidence_id,
            stance=stance,
            strength=strength,
            rationale=rationale,
            assessor=assessor,
            assessment_id=assessment_id or str(uuid4()),
        )

        with self._lock:
            if claim_id not in self._claims:
                raise UnknownClaimError(
                    f"Unknown claim: {claim_id}"
                )

            if evidence_id not in self._evidence:
                raise UnknownEvidenceError(
                    f"Unknown evidence: {evidence_id}"
                )

            if assessment.assessment_id in self._assessments:
                raise DuplicateAssessmentError(
                    "Assessment identifier already exists"
                )

            unique_key = (
                claim_id,
                evidence_id,
                assessor.strip().lower(),
            )

            if unique_key in self._assessment_keys:
                raise DuplicateAssessmentError(
                    "This assessor has already assessed "
                    "this evidence for this claim"
                )

            self._assessments[
                assessment.assessment_id
            ] = assessment

            self._assessment_keys.add(unique_key)

            self._revision += 1

            return assessment

    def remove_assessment(
        self,
        assessment_id: str,
    ) -> EvidenceAssessment:
        """Remove an assessment without deleting its source."""

        with self._lock:
            try:
                assessment = self._assessments.pop(
                    assessment_id
                )
            except KeyError as exc:
                raise EvidenceGraphError(
                    f"Unknown assessment: {assessment_id}"
                ) from exc

            unique_key = (
                assessment.claim_id,
                assessment.evidence_id,
                assessment.assessor.strip().lower(),
            )

            self._assessment_keys.discard(unique_key)
            self._revision += 1

            return assessment

    # --------------------------------------------------------
    # Claim lifecycle
    # --------------------------------------------------------

    def retract_claim(
        self,
        claim_id: str,
    ) -> None:
        """
        Retract a claim while retaining its history and evidence.

        Retraction is deliberately separate from refutation.
        A retracted claim is not automatically considered false.
        """

        with self._lock:
            if claim_id not in self._claims:
                raise UnknownClaimError(
                    f"Unknown claim: {claim_id}"
                )

            if claim_id not in self._retracted_claims:
                self._retracted_claims.add(claim_id)
                self._revision += 1

    # --------------------------------------------------------
    # Source independence and duplicate detection
    # --------------------------------------------------------

    def _source_group(
        self,
        evidence: EvidenceSource,
    ) -> str:
        """
        Determine an approximate source family.

        Explicit source_group takes precedence, followed by
        publisher, URL hostname, and finally evidence identifier.
        """

        if evidence.source_group:
            return _normalise_group(
                evidence.source_group
            )

        if evidence.publisher:
            return _normalise_group(
                evidence.publisher
            )

        if evidence.uri:
            try:
                hostname = urlsplit(
                    evidence.uri
                ).hostname

                if hostname:
                    return hostname.lower()
            except ValueError:
                pass

        return f"evidence:{evidence.evidence_id}"

    def duplicate_content_groups(
        self,
    ) -> dict[str, tuple[str, ...]]:
        """
        Find evidence records sharing the same content hash.

        Matching hashes suggest identical content. They do not
        prove that the surrounding sources have identical origin.
        """

        with self._lock:
            groups: dict[str, list[str]] = {}

            for evidence in self._evidence.values():
                if not evidence.content_hash:
                    continue

                key = evidence.content_hash.strip().lower()

                groups.setdefault(key, []).append(
                    evidence.evidence_id
                )

            return {
                digest: tuple(sorted(ids))
                for digest, ids in groups.items()
                if len(ids) > 1
            }

    def content_fingerprint(
        self,
        evidence_id: str,
    ) -> str:
        """
        Return a stable fingerprint of an evidence record's
        identifying metadata.

        This is not a fingerprint of the original document bytes.
        Use content_hash for that purpose.
        """

        evidence = self.get_evidence(evidence_id)

        payload = {
            "title": evidence.title.strip().lower(),
            "uri": evidence.uri,
            "publisher": evidence.publisher,
            "kind": evidence.kind.value,
            "content_hash": evidence.content_hash,
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    # --------------------------------------------------------
    # Claim analysis
    # --------------------------------------------------------

    def claim_report(
        self,
        claim_id: str,
    ) -> ClaimEvidenceReport:
        """
        Generate a deterministic evidence report.

        Within each source group, the strongest assessment for
        each stance is counted. This reduces inflation caused by
        copied or repeated reporting from the same source family.
        """

        with self._lock:
            claim = self._claims.get(claim_id)

            if claim is None:
                raise UnknownClaimError(
                    f"Unknown claim: {claim_id}"
                )

            relevant = [
                assessment
                for assessment in self._assessments.values()
                if assessment.claim_id == claim_id
            ]

            relevant.sort(
                key=lambda item: (
                    item.evidence_id,
                    item.assessor,
                    item.assessment_id,
                )
            )

            group_support: dict[str, float] = {}
            group_refute: dict[str, float] = {}

            detailed: list[dict[str, Any]] = []
            unique_evidence: set[str] = set()
            relevant_groups: set[str] = set()

            for assessment in relevant:
                evidence = self._evidence[
                    assessment.evidence_id
                ]

                group = self._source_group(evidence)

                unique_evidence.add(
                    assessment.evidence_id
                )

                relevant_groups.add(group)

                weight = (
                    evidence.reliability
                    * assessment.strength
                )

                if assessment.stance == EvidenceStance.SUPPORTS:
                    group_support[group] = max(
                        group_support.get(group, 0.0),
                        weight,
                    )

                elif assessment.stance == EvidenceStance.REFUTES:
                    group_refute[group] = max(
                        group_refute.get(group, 0.0),
                        weight,
                    )

                detailed.append({
                    "assessment_id": assessment.assessment_id,
                    "evidence_id": assessment.evidence_id,
                    "evidence_title": evidence.title,
                    "evidence_kind": evidence.kind.value,
                    "source_uri": evidence.uri,
                    "source_group": group,
                    "reliability": evidence.reliability,
                    "stance": assessment.stance.value,
                    "strength": assessment.strength,
                    "weight": weight,
                    "assessor": assessment.assessor,
                    "rationale": assessment.rationale,
                    "assessed_at": (
                        assessment.assessed_at.isoformat()
                    ),
                })

            support_weight = sum(
                group_support.values()
            )

            refute_weight = sum(
                group_refute.values()
            )

            total_weight = (
                support_weight + refute_weight
            )

            if total_weight > 0:
                balance = (
                    support_weight - refute_weight
                ) / total_weight
            else:
                balance = 0.0

            contested = (
                support_weight > 0
                and refute_weight > 0
                and abs(balance) <= self.contest_margin
            )

            if claim_id in self._retracted_claims:
                status = ClaimStatus.RETRACTED

            elif total_weight < self.minimum_evidence_weight:
                status = ClaimStatus.INSUFFICIENT

            elif contested:
                status = ClaimStatus.CONTESTED

            elif support_weight > refute_weight:
                status = ClaimStatus.SUPPORTED

            elif refute_weight > support_weight:
                status = ClaimStatus.REFUTED

            else:
                status = ClaimStatus.INSUFFICIENT

            return ClaimEvidenceReport(
                claim_id=claim.claim_id,
                statement=claim.statement,
                status=status,
                evidence_count=len(unique_evidence),
                assessment_count=len(relevant),
                independent_source_count=len(
                    relevant_groups
                ),
                support_weight=round(
                    support_weight,
                    8,
                ),
                refute_weight=round(
                    refute_weight,
                    8,
                ),
                evidence_balance=round(
                    balance,
                    8,
                ),
                is_contested=contested,
                revision=self._revision,
                assessments=tuple(detailed),
            )

    # --------------------------------------------------------
    # Graph summaries
    # --------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return a system-level evidence graph summary."""

        with self._lock:
            statuses = {
                status.value: 0
                for status in ClaimStatus
            }

            for claim_id in self._claims:
                report = self.claim_report(claim_id)
                statuses[report.status.value] += 1

            return {
                "schema_version": SCHEMA_VERSION,
                "revision": self._revision,
                "evidence_count": len(self._evidence),
                "claim_count": len(self._claims),
                "assessment_count": len(
                    self._assessments
                ),
                "retracted_claim_count": len(
                    self._retracted_claims
                ),
                "duplicate_content_group_count": len(
                    self.duplicate_content_groups()
                ),
                "claim_statuses": statuses,
            }

    # --------------------------------------------------------
    # Persistence snapshots
    # --------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """
        Export graph state into JSON-compatible data.

        The snapshot contains source metadata and assessments,
        not the full contents of external documents.
        """

        with self._lock:
            evidence = [
                {
                    **asdict(item),
                    "kind": item.kind.value,
                }
                for item in sorted(
                    self._evidence.values(),
                    key=lambda item: item.evidence_id,
                )
            ]

            claims = [
                asdict(item)
                for item in sorted(
                    self._claims.values(),
                    key=lambda item: item.claim_id,
                )
            ]

            assessments = [
                {
                    **asdict(item),
                    "stance": item.stance.value,
                }
                for item in sorted(
                    self._assessments.values(),
                    key=lambda item: item.assessment_id,
                )
            ]

            return _json_safe({
                "schema_version": SCHEMA_VERSION,
                "revision": self._revision,
                "minimum_evidence_weight": (
                    self.minimum_evidence_weight
                ),
                "contest_margin": self.contest_margin,
                "evidence": evidence,
                "claims": claims,
                "assessments": assessments,
                "retracted_claims": sorted(
                    self._retracted_claims
                ),
            })

    def to_json(
        self,
        *,
        indent: int = 2,
    ) -> str:
        """Serialise the graph snapshot as JSON."""

        return json.dumps(
            self.snapshot(),
            indent=indent,
            ensure_ascii=False,
            sort_keys=True,
        )

    # --------------------------------------------------------
    # Integrity checks
    # --------------------------------------------------------

    def validate_integrity(self) -> dict[str, Any]:
        """
        Check internal graph references and assessment indexes.

        Returns a structured report rather than silently repairing
        potentially corrupted state.
        """

        with self._lock:
            issues: list[str] = []

            for assessment in self._assessments.values():
                if assessment.claim_id not in self._claims:
                    issues.append(
                        "Assessment references missing claim: "
                        + assessment.assessment_id
                    )

                if assessment.evidence_id not in self._evidence:
                    issues.append(
                        "Assessment references missing evidence: "
                        + assessment.assessment_id
                    )

                expected_key = (
                    assessment.claim_id,
                    assessment.evidence_id,
                    assessment.assessor.strip().lower(),
                )

                if expected_key not in self._assessment_keys:
                    issues.append(
                        "Assessment index entry is missing: "
                        + assessment.assessment_id
                    )

            for claim_id in self._retracted_claims:
                if claim_id not in self._claims:
                    issues.append(
                        "Retraction references missing claim: "
                        + claim_id
                    )

            return {
                "valid": not issues,
                "revision": self._revision,
                "issues": issues,
                "evidence_count": len(self._evidence),
                "claim_count": len(self._claims),
                "assessment_count": len(
                    self._assessments
                ),
            }


__all__ = [
    "SCHEMA_VERSION",
    "EvidenceGraphError",
    "DuplicateEvidenceError",
    "DuplicateClaimError",
    "DuplicateAssessmentError",
    "UnknownEvidenceError",
    "UnknownClaimError",
    "EvidenceKind",
    "EvidenceStance",
    "ClaimStatus",
    "EvidenceSource",
    "ResearchClaim",
    "EvidenceAssessment",
    "ClaimEvidenceReport",
    "EvidenceGraph",
]
