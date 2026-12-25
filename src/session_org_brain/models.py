"""Universal domain-agnostic data models for sessions, turns, analysis, and Org Brain graph."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DiscoveredSource:
    """Single discovered local harness store or export artifact."""

    source_id: str
    harness_id: str
    adapter: str
    kind: str
    path: str
    size_bytes: int
    modified_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolEvent:
    """Normalized tool invocation or action observed inside a session turn."""

    tool_name: str
    status: str = "observed"
    call_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CanonicalTurn:
    """Universal normalized turn extracted from any coding harness or export."""

    turn_id: str
    session_id: str
    harness_id: str
    ordinal: int
    role: str
    text: str
    timestamp_utc: str = ""
    model: str = ""
    token_input: int = 0
    token_output: int = 0
    tool_events: tuple[ToolEvent, ...] = ()
    content_sha256: str = ""
    secret_redactions: int = 0
    pii_redactions: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tool_events"] = [ev.to_dict() for ev in self.tool_events]
        return payload


@dataclass(frozen=True)
class CanonicalSession:
    """Universal normalized session spanning user prompts, agent responses, and tool usage."""

    session_id: str
    harness_id: str
    adapter: str
    source_path: str
    title: str
    workspace_hint: str
    started_utc: str
    ended_utc: str
    model_hint: str
    turns: tuple[CanonicalTurn, ...]
    session_sha256: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["turns"] = [turn.to_dict() for turn in self.turns]
        return payload


@dataclass(frozen=True)
class AnalogScore:
    """Continuous 0-100 analog confidence score with explicit reason and usable threshold."""

    confidence_0_100: int
    usable_floor_0_100: int
    reason: str

    @property
    def meets_usable_floor(self) -> bool:
        return self.confidence_0_100 >= self.usable_floor_0_100

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence_0_100": self.confidence_0_100,
            "usable_floor_0_100": self.usable_floor_0_100,
            "meets_usable_floor": self.meets_usable_floor,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExtractedSignal:
    """Direction, standing directive, idea, or friction signal extracted with provenance."""

    signal_id: str
    kind: str
    category: str
    statement: str
    keywords: tuple[str, ...]
    harness_id: str
    session_id: str
    turn_id: str
    timestamp_utc: str
    polarity: str
    analog_score: AnalogScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "kind": self.kind,
            "category": self.category,
            "statement": self.statement,
            "keywords": list(self.keywords),
            "harness_id": self.harness_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "timestamp_utc": self.timestamp_utc,
            "polarity": self.polarity,
            "analog_score": self.analog_score.to_dict(),
        }


@dataclass(frozen=True)
class TopicCluster:
    """Coherent topic cluster discovered across prompts, turns, and harnesses."""

    topic_id: str
    label: str
    keywords: tuple[str, ...]
    turn_count: int
    session_count: int
    harnesses: tuple[str, ...]
    first_seen_utc: str
    last_seen_utc: str
    sample_snippets: tuple[str, ...]
    session_ids: tuple[str, ...]
    analog_score: AnalogScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "label": self.label,
            "keywords": list(self.keywords),
            "turn_count": self.turn_count,
            "session_count": self.session_count,
            "harnesses": list(self.harnesses),
            "first_seen_utc": self.first_seen_utc,
            "last_seen_utc": self.last_seen_utc,
            "sample_snippets": list(self.sample_snippets),
            "session_ids": list(self.session_ids),
            "analog_score": self.analog_score.to_dict(),
        }


@dataclass(frozen=True)
class RepeatedQuestionCluster:
    """Cluster of semantically or lexically repeated questions across sessions/harnesses."""

    cluster_id: str
    canonical_question: str
    occurrence_count: int
    session_count: int
    harnesses: tuple[str, ...]
    resolved_count: int
    unresolved_count: int
    first_asked_utc: str
    last_asked_utc: str
    variants: tuple[str, ...]
    session_ids: tuple[str, ...]
    analog_score: AnalogScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "canonical_question": self.canonical_question,
            "occurrence_count": self.occurrence_count,
            "session_count": self.session_count,
            "harnesses": list(self.harnesses),
            "resolved_count": self.resolved_count,
            "unresolved_count": self.unresolved_count,
            "first_asked_utc": self.first_asked_utc,
            "last_asked_utc": self.last_asked_utc,
            "variants": list(self.variants),
            "session_ids": list(self.session_ids),
            "analog_score": self.analog_score.to_dict(),
        }


@dataclass(frozen=True)
class ContentionRecord:
    """Potential direction drift or conflicting constraint across sessions with 0-100 analog score."""

    contention_id: str
    shared_terms: tuple[str, ...]
    earlier_signal_id: str
    earlier_statement: str
    earlier_harness: str
    earlier_utc: str
    later_signal_id: str
    later_statement: str
    later_harness: str
    later_utc: str
    analog_score: AnalogScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "contention_id": self.contention_id,
            "shared_terms": list(self.shared_terms),
            "earlier_signal_id": self.earlier_signal_id,
            "earlier_statement": self.earlier_statement,
            "earlier_harness": self.earlier_harness,
            "earlier_utc": self.earlier_utc,
            "later_signal_id": self.later_signal_id,
            "later_statement": self.later_statement,
            "later_harness": self.later_harness,
            "later_utc": self.later_utc,
            "analog_score": self.analog_score.to_dict(),
        }


@dataclass(frozen=True)
class KnowledgeNode:
    """Node in the unified Org Brain property graph."""

    node_id: str
    node_type: str
    label: str
    summary: str
    confidence_0_100: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KnowledgeEdge:
    """Typed directed edge in the unified Org Brain property graph."""

    edge_id: str
    src_id: str
    dst_id: str
    relation: str
    weight_0_100: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisBundle:
    """Complete deterministic analytical understanding generated from ingested sessions."""

    analysis_sha256: str
    regime: str
    usable_confidence_0_100: int
    session_count: int
    turn_count: int
    user_prompt_count: int
    assistant_response_count: int
    secret_redaction_count: int
    pii_redaction_count: int
    harness_breakdown: dict[str, dict[str, int]]
    top_tools: list[dict[str, Any]]
    directions: tuple[ExtractedSignal, ...]
    ideas: tuple[ExtractedSignal, ...]
    topics: tuple[TopicCluster, ...]
    repeated_questions: tuple[RepeatedQuestionCluster, ...]
    contentions: tuple[ContentionRecord, ...]
    nodes: tuple[KnowledgeNode, ...]
    edges: tuple[KnowledgeEdge, ...]
    cloud_synthesis_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_sha256": self.analysis_sha256,
            "regime": self.regime,
            "usable_confidence_0_100": self.usable_confidence_0_100,
            "session_count": self.session_count,
            "turn_count": self.turn_count,
            "user_prompt_count": self.user_prompt_count,
            "assistant_response_count": self.assistant_response_count,
            "secret_redaction_count": self.secret_redaction_count,
            "pii_redaction_count": self.pii_redaction_count,
            "harness_breakdown": self.harness_breakdown,
            "top_tools": self.top_tools,
            "directions": [item.to_dict() for item in self.directions],
            "ideas": [item.to_dict() for item in self.ideas],
            "topics": [item.to_dict() for item in self.topics],
            "repeated_questions": [item.to_dict() for item in self.repeated_questions],
            "contentions": [item.to_dict() for item in self.contentions],
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "cloud_synthesis_summary": self.cloud_synthesis_summary,
        }
