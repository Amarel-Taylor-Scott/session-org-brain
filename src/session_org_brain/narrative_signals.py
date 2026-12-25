"""Domain-agnostic narrative, timeline, affective/activation, statement, deception-indicator, and fidelity-vs-realism analyzer."""

from __future__ import annotations

import csv
import html
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .canonical import canonical_sha256, short_id
from .document_adapters import DocumentRecord
from .grid_runtime import NodeGrid, load_grid, load_json_config
from .models import CanonicalSession

_NARRATIVE_GRID_FILENAME = "narrative_signal_grid.json"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")
_ISO_DATE_RE = re.compile(r"\b(?P<year>(?:19|20)\d{2})[.\-/](?P<month>0?[1-9]|1[0-2])[.\-/](?P<day>0?[1-9]|[12]\d|3[01])\b")
_DMY_MONTH_RE = re.compile(
    r"\b(?P<day>0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?,?\s+(?P<year>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_MDY_MONTH_RE = re.compile(
    r"\b(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(?P<day>0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+(?P<year>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_MY_MONTH_RE = re.compile(
    r"\b(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?,?\s+(?P<year>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_UPPER_WORD_RE = re.compile(r"\b[A-Z]{4,}\b")


@dataclass(frozen=True)
class TimelineEvent:
    """Single chronological event extracted from a document with section and page provenance."""

    event_id: str
    doc_id: str
    doc_title: str
    iso_date: str
    precision: str
    page_start: int
    section_heading: str
    phase: str
    activation_0_100: int
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChronologyAnomaly:
    """Potential temporal inconsistency or unexplained multi-period gap with benign explanation."""

    anomaly_id: str
    doc_id: str
    doc_title: str
    kind: str
    earlier_date: str
    later_date: str
    delta_days: int
    severity_0_100: int
    summary: str
    benign_alternative: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AffectiveProfile:
    """Continuous 0-100 affective, excitement, and activation trajectory across a narrative."""

    distress_and_fear_0_100: int
    anger_and_indignation_0_100: int
    trust_hope_and_relief_0_100: int
    excitement_and_anticipation_0_100: int
    exhaustion_and_resignation_0_100: int
    activation_level_0_100: int
    activation_volatility_0_100: int
    peak_activation_shift_0_100: int
    dominant_affect: str
    activation_arc_0_100: tuple[int, ...] = field(default_factory=tuple)
    excitement_arc_0_100: tuple[int, ...] = field(default_factory=tuple)
    distress_arc_0_100: tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["activation_arc_0_100"] = list(self.activation_arc_0_100)
        payload["excitement_arc_0_100"] = list(self.excitement_arc_0_100)
        payload["distress_arc_0_100"] = list(self.distress_arc_0_100)
        return payload


@dataclass(frozen=True)
class StatementRecord:
    """Typed statement, claim, rebuttal, or interrogatory turn with specificity scoring."""

    statement_id: str
    doc_id: str
    doc_title: str
    statement_class: str
    page_start: int
    section_heading: str
    specificity_0_100: int
    has_date: bool
    has_amount: bool
    has_citation: bool
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IndicatorAssessment:
    """Continuous 0-100 indicator score paired with concrete excerpts and benign alternatives."""

    indicator_name: str
    score_0_100: int
    usable_floor_0_100: int
    evidence_count: int
    evidence_snippets: tuple[str, ...]
    benign_alternative_explanations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "indicator_name": self.indicator_name,
            "score_0_100": self.score_0_100,
            "usable_floor_0_100": self.usable_floor_0_100,
            "meets_usable_floor": self.score_0_100 >= self.usable_floor_0_100,
            "evidence_count": self.evidence_count,
            "evidence_snippets": list(self.evidence_snippets),
            "benign_alternative_explanations": list(self.benign_alternative_explanations),
        }


@dataclass(frozen=True)
class FidelityRealismAssessment:
    """Dual-axis evaluation separating structural/evidentiary fidelity from ecological realism."""

    fidelity_0_100: int
    realism_0_100: int
    fidelity_realism_gap: int
    quadrant: str
    fidelity_subscores: dict[str, int]
    realism_subscores: dict[str, int]
    synthetic_cliche_hits: int
    sentence_length_cv: float
    diagnostic_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentNarrativeProfile:
    """Complete multi-dimensional narrative, timeline, affect, claim, and fidelity profile."""

    doc_id: str
    title: str
    filename: str
    format_kind: str
    genre: str
    total_pages: int
    text_pages: int
    image_only_pages: int
    text_coverage_0_100: int
    word_count: int
    sentence_count: int
    section_count: int
    redaction_marker_count: int
    dominant_arc_phase: str
    narrative_phase_scores_0_100: dict[str, int]
    timeline_span: str
    timeline_event_count: int
    chronology_anomaly_count: int
    statement_counts: dict[str, int]
    affective_profile: AffectiveProfile
    indicators: tuple[IndicatorAssessment, ...]
    fidelity_realism: FidelityRealismAssessment
    timeline_events: tuple[TimelineEvent, ...]
    chronology_anomalies: tuple[ChronologyAnomaly, ...]
    key_statements: tuple[StatementRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "filename": self.filename,
            "format_kind": self.format_kind,
            "genre": self.genre,
            "total_pages": self.total_pages,
            "text_pages": self.text_pages,
            "image_only_pages": self.image_only_pages,
            "text_coverage_0_100": self.text_coverage_0_100,
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "section_count": self.section_count,
            "redaction_marker_count": self.redaction_marker_count,
            "dominant_arc_phase": self.dominant_arc_phase,
            "narrative_phase_scores_0_100": dict(self.narrative_phase_scores_0_100),
            "timeline_span": self.timeline_span,
            "timeline_event_count": self.timeline_event_count,
            "chronology_anomaly_count": self.chronology_anomaly_count,
            "statement_counts": dict(self.statement_counts),
            "affective_profile": self.affective_profile.to_dict(),
            "indicators": [ind.to_dict() for ind in self.indicators],
            "fidelity_realism": self.fidelity_realism.to_dict(),
            "timeline_events": [ev.to_dict() for ev in self.timeline_events],
            "chronology_anomalies": [an.to_dict() for an in self.chronology_anomalies],
            "key_statements": [st.to_dict() for st in self.key_statements],
        }


@dataclass(frozen=True)
class NarrativeIntelligenceReport:
    """Corpus-wide narrative, timeline, behavioral signal, and fidelity-vs-realism report."""

    regime: str
    document_count: int
    ocr_needed_document_count: int
    total_words: int
    total_timeline_events: int
    total_chronology_anomalies: int
    total_statements: int
    quadrant_counts: dict[str, int]
    genre_counts: dict[str, int]
    mean_fidelity_0_100: int
    mean_realism_0_100: int
    mean_activation_0_100: int
    documents: tuple[DocumentNarrativeProfile, ...]
    master_timeline: tuple[TimelineEvent, ...]
    challenge_scenarios: tuple[dict[str, Any], ...]
    intel_bits: tuple[dict[str, Any], ...]
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "document_count": self.document_count,
            "ocr_needed_document_count": self.ocr_needed_document_count,
            "total_words": self.total_words,
            "total_timeline_events": self.total_timeline_events,
            "total_chronology_anomalies": self.total_chronology_anomalies,
            "total_statements": self.total_statements,
            "quadrant_counts": dict(self.quadrant_counts),
            "genre_counts": dict(self.genre_counts),
            "mean_fidelity_0_100": self.mean_fidelity_0_100,
            "mean_realism_0_100": self.mean_realism_0_100,
            "mean_activation_0_100": self.mean_activation_0_100,
            "documents": [d.to_dict() for d in self.documents],
            "master_timeline": [ev.to_dict() for ev in self.master_timeline],
            "challenge_scenarios": list(self.challenge_scenarios),
            "intel_bits": list(self.intel_bits),
            "report_sha256": self.report_sha256,
        }


def load_narrative_signal_config() -> dict[str, Any]:
    """Load declarative narrative signal NodeGrid specification."""
    return load_json_config(_NARRATIVE_GRID_FILENAME)


def _resolve_ns_cell(cfg: dict[str, Any], regime: str | None) -> tuple[str, dict[str, Any]]:
    regimes = cfg.get("regimes", {})
    chosen = regime or str(cfg.get("default_regime", "default"))
    if chosen not in regimes:
        chosen = str(cfg.get("default_regime", "default"))
    return (chosen, dict(regimes.get(chosen, {})))


def _clamp_score(value: float, scale_max: int) -> int:
    if value <= 0.0:
        return 0
    if value >= float(scale_max):
        return scale_max
    return int(round(value))


def _count_lexicon_hits(
    text_lower: str,
    terms: list[str],
    word_counts: Counter[str] | None = None,
) -> int:
    counts = word_counts if word_counts is not None else Counter(_WORD_RE.findall(text_lower))
    hits = 0
    for term in terms:
        tok = str(term).lower()
        if not tok:
            continue
        if " " in tok:
            hits += text_lower.count(tok)
        else:
            hits += counts.get(tok, 0)
    return hits


def _density_score(hits: int, word_count: int, per_k: int, multiplier: float, scale_max: int) -> int:
    if hits <= 0 or word_count <= 0:
        return 0
    per_k_val = (float(hits) * float(per_k)) / float(max(1, word_count))
    return _clamp_score(per_k_val * multiplier, scale_max)


def _extract_sentences(text: str, min_chars: int) -> list[str]:
    out: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text):
        cleaned = " ".join(raw.split()).strip()
        if len(cleaned) >= min_chars:
            out.append(cleaned)
    return out


def _compute_activation(text: str, cfg: dict[str, Any], scale_max: int) -> int:
    consts = cfg.get("constants", {})
    act_cfg = consts.get("activation_cues", {})
    per_k = int(consts.get("density_per_k_words", 1))
    words = _WORD_RE.findall(text)
    word_count = max(1, len(words))
    lower = text.lower()
    word_counts = Counter(_WORD_RE.findall(lower))

    arousal_hits = _count_lexicon_hits(lower, act_cfg.get("high_arousal_verbs_and_markers", []), word_counts)
    somatic_hits = _count_lexicon_hits(lower, act_cfg.get("somatic_and_behavioral_cues", []), word_counts)
    lex_score = _density_score(arousal_hits, word_count, per_k, float(act_cfg.get("density_multiplier", 1)), scale_max)
    somatic_score = _density_score(somatic_hits, word_count, per_k, float(act_cfg.get("density_multiplier", 1)) * float(consts.get("half_divisor", 1)), scale_max)

    exclamations = text.count("!")
    upper_words = len(_UPPER_WORD_RE.findall(text))
    punct_score = _clamp_score(
        (float(exclamations) * float(act_cfg.get("exclamation_multiplier", 1)) * float(per_k) / float(word_count))
        + (float(upper_words) / float(word_count)) * float(act_cfg.get("caps_ratio_multiplier", 1)),
        scale_max,
    )

    sents = _extract_sentences(text, int(consts.get("min_sentence_chars", 1)))
    short_cap = int(act_cfg.get("short_sentence_word_cap", 1))
    short_ratio = (
        float(sum(1 for s in sents if len(s.split()) <= short_cap)) / float(max(1, len(sents)))
        if sents
        else 0.0
    )
    tempo_score = _clamp_score(short_ratio * float(act_cfg.get("short_sentence_multiplier", 1)), scale_max)

    w_lex = float(act_cfg.get("weight_lexicon_pct", 0))
    w_punct = float(act_cfg.get("weight_punctuation_and_caps_pct", 0))
    w_tempo = float(act_cfg.get("weight_clause_tempo_pct", 0))
    w_som = float(act_cfg.get("weight_somatic_and_arousal_pct", 0))
    total_w = max(1.0, w_lex + w_punct + w_tempo + w_som)
    weighted = (
        float(lex_score) * w_lex
        + float(punct_score) * w_punct
        + float(tempo_score) * w_tempo
        + float(somatic_score) * w_som
    ) / total_w
    return _clamp_score(weighted, scale_max)


def _extract_dates_from_sentence(sentence: str, cfg: dict[str, Any]) -> list[tuple[str, str, date]]:
    consts = cfg.get("constants", {})
    min_year = int(consts.get("min_year", 1))
    max_year = int(consts.get("max_year", 1))
    months = {str(k).lower(): int(v) for k, v in consts.get("month_names", {}).items()}
    found: list[tuple[str, str, date]] = []
    seen: set[str] = set()

    def _add(y: int, m: int, d: int, precision: str) -> None:
        if y < min_year or y > max_year:
            return
        try:
            dt = date(y, m, d)
        except ValueError:
            return
        iso = dt.strftime("%Y-%m-%d") if precision == "day" else dt.strftime("%Y-%m")
        if iso not in seen:
            seen.add(iso)
            found.append((iso, precision, dt))

    for match in _ISO_DATE_RE.finditer(sentence):
        _add(int(match.group("year")), int(match.group("month")), int(match.group("day")), "day")
    for match in _DMY_MONTH_RE.finditer(sentence):
        mon = months.get(match.group("mon").lower().rstrip("."), 0)
        if mon > 0:
            _add(int(match.group("year")), mon, int(match.group("day")), "day")
    for match in _MDY_MONTH_RE.finditer(sentence):
        mon = months.get(match.group("mon").lower().rstrip("."), 0)
        if mon > 0:
            _add(int(match.group("year")), mon, int(match.group("day")), "day")
    if not found:
        for match in _MY_MONTH_RE.finditer(sentence):
            mon = months.get(match.group("mon").lower().rstrip("."), 0)
            if mon > 0:
                _add(int(match.group("year")), mon, 1, "month")
    return found


def _dominant_phase(text_lower: str, phase_lexicons: dict[str, list[str]]) -> str:
    word_counts = Counter(_WORD_RE.findall(text_lower))
    best_phase = "onboarding_and_setup"
    best_hits = 0
    for phase, terms in phase_lexicons.items():
        hits = _count_lexicon_hits(text_lower, terms, word_counts)
        if hits > best_hits:
            best_hits = hits
            best_phase = phase
    return best_phase


def _compute_sentence_cv(sentences: list[str]) -> float:
    if not sentences:
        return 0.0
    lengths = [float(len(s.split())) for s in sentences]
    mean = sum(lengths) / float(len(lengths))
    if mean <= 0.0:
        return 0.0
    variance = sum((val - mean) * (val - mean) for val in lengths) / float(len(lengths))
    return math.sqrt(variance) / mean


def _analyze_single_document(
    record: DocumentRecord,
    *,
    cfg: dict[str, Any],
    cell: dict[str, Any],
    grid: NodeGrid,
) -> DocumentNarrativeProfile:
    consts = cfg.get("constants", {})
    scale_max = int(consts.get("scale_max", 1))
    per_k = int(consts.get("density_per_k_words", 1))
    min_sent_chars = int(consts.get("min_sentence_chars", 1))
    max_excerpt = int(consts.get("max_excerpt_chars", 1))
    max_snippet = int(consts.get("max_evidence_snippet_chars", 1))
    bucket_count = int(consts.get("arc_bucket_count", 1))
    usable_floor = int(cell.get("usable_confidence_floor_0_100", 0))
    max_events = int(cell.get("max_timeline_events_per_doc", 0))
    max_claims = int(cell.get("max_claims_per_doc", 0))
    max_ev_axis = int(cell.get("max_indicator_evidences_per_axis", 0))
    back_jump_days = int(cell.get("chronology_backward_jump_days", 0))
    large_gap_days = int(cell.get("chronology_large_gap_days", 0))

    phase_lexicons = consts.get("narrative_phase_lexicons", {})
    affect_lexicons = consts.get("affective_lexicons", {})
    act_cfg = consts.get("activation_cues", {})
    stmt_rules_raw = consts.get("statement_classification_rules", {})
    dec_cfg = consts.get("deception_and_false_info_rules", {})
    fr_cfg = consts.get("fidelity_realism_config", {})

    stmt_rules = {
        k: [re.compile(str(pat), re.IGNORECASE) for pat in pats]
        for k, pats in stmt_rules_raw.items()
    }
    free_res = [re.compile(str(p), re.IGNORECASE) for p in dec_cfg.get("free_or_denial_patterns", [])]
    charge_res = [re.compile(str(p), re.IGNORECASE) for p in dec_cfg.get("charge_or_retention_patterns", [])]
    exhibit_re = re.compile(str(dec_cfg.get("exhibit_reference_pattern", "")), re.IGNORECASE)
    money_re = re.compile(str(dec_cfg.get("money_amount_pattern", "")), re.IGNORECASE)

    full_text = "\n\n".join(sec.text for sec in record.sections)
    full_lower = full_text.lower()
    all_words = _WORD_RE.findall(full_text)
    full_word_counts = Counter(w.lower() for w in all_words)
    word_count = len(all_words)
    all_sentences = _extract_sentences(full_text, min_sent_chars)
    sentence_count = len(all_sentences)

    # 1. Narrative phases
    phase_mult = float(act_cfg.get("density_multiplier", 1))
    phase_scores: dict[str, int] = {}
    for phase, terms in phase_lexicons.items():
        hits = _count_lexicon_hits(full_lower, terms, full_word_counts)
        phase_scores[phase] = _density_score(hits, word_count, per_k, phase_mult, scale_max)
    dominant_phase = max(phase_scores, key=lambda k: phase_scores[k]) if phase_scores else "onboarding_and_setup"

    # 2. Affective axes & bucketed activation/excitement/distress arcs
    affect_scores: dict[str, int] = {}
    for axis, terms in affect_lexicons.items():
        hits = _count_lexicon_hits(full_lower, terms, full_word_counts)
        affect_scores[axis] = _density_score(hits, word_count, per_k, phase_mult, scale_max)
    dominant_affect = max(affect_scores, key=lambda k: affect_scores[k]) if affect_scores else "trust_hope_and_relief"
    overall_activation = _compute_activation(full_text, cfg, scale_max)

    activation_arc: list[int] = []
    excitement_arc: list[int] = []
    distress_arc: list[int] = []
    if all_sentences:
        step = max(1, (len(all_sentences) + bucket_count - 1) // max(1, bucket_count))
        idx = 0
        while idx < len(all_sentences) and len(activation_arc) < bucket_count:
            chunk = " ".join(all_sentences[idx : idx + step])
            chunk_words = max(1, len(_WORD_RE.findall(chunk)))
            chunk_low = chunk.lower()
            activation_arc.append(_compute_activation(chunk, cfg, scale_max))
            excitement_arc.append(
                _density_score(
                    _count_lexicon_hits(chunk_low, affect_lexicons.get("excitement_and_anticipation", [])),
                    chunk_words,
                    per_k,
                    phase_mult,
                    scale_max,
                )
            )
            distress_arc.append(
                _density_score(
                    _count_lexicon_hits(chunk_low, affect_lexicons.get("distress_and_fear", [])),
                    chunk_words,
                    per_k,
                    phase_mult,
                    scale_max,
                )
            )
            idx += step
    shifts = [
        abs(activation_arc[i + 1] - activation_arc[i])
        for i in range(max(0, len(activation_arc) - 1))
    ]
    peak_shift = max(shifts) if shifts else 0
    avg_shift = int(round(sum(shifts) / float(len(shifts)))) if shifts else 0
    activation_volatility = _clamp_score(
        (float(avg_shift) + float(peak_shift)) / float(consts.get("half_divisor", 1)),
        scale_max,
    )

    affective_profile = AffectiveProfile(
        distress_and_fear_0_100=affect_scores.get("distress_and_fear", 0),
        anger_and_indignation_0_100=affect_scores.get("anger_and_indignation", 0),
        trust_hope_and_relief_0_100=affect_scores.get("trust_hope_and_relief", 0),
        excitement_and_anticipation_0_100=affect_scores.get("excitement_and_anticipation", 0),
        exhaustion_and_resignation_0_100=affect_scores.get("exhaustion_and_resignation", 0),
        activation_level_0_100=overall_activation,
        activation_volatility_0_100=activation_volatility,
        peak_activation_shift_0_100=peak_shift,
        dominant_affect=dominant_affect,
        activation_arc_0_100=tuple(activation_arc),
        excitement_arc_0_100=tuple(excitement_arc),
        distress_arc_0_100=tuple(distress_arc),
    )

    # 3. Timeline extraction & statements extraction in section order
    raw_events: list[tuple[date, TimelineEvent]] = []
    doc_order_dates: list[tuple[date, str, str]] = []
    statements: list[StatementRecord] = []
    statement_counts: Counter[str] = Counter()
    free_snippets: list[str] = []
    charge_snippets: list[str] = []
    evasion_snippets: list[str] = []
    urgency_snippets: list[str] = []
    false_info_snippets: list[str] = []
    referenced_exhibits: set[str] = set()
    heading_exhibits: set[str] = set()
    total_amount_hits = 0
    total_citation_hits = 0

    evasion_cues = [str(c).lower() for c in dec_cfg.get("evasion_and_distancing_cues", [])]
    urgency_cues = [str(c).lower() for c in dec_cfg.get("urgency_and_pressure_cues", [])]
    false_cues = [str(c).lower() for c in dec_cfg.get("false_or_misleading_info_cues", [])]
    stat_res = stmt_rules.get("statutory_or_normative_reference", [])

    for sec in record.sections:
        for ex_m in exhibit_re.finditer(sec.heading):
            heading_exhibits.add(ex_m.group(1).upper())
        sec_sents = _extract_sentences(sec.text, min_sent_chars)
        for sent in sec_sents:
            sent_low = sent.lower()
            excerpt = sent[:max_excerpt]
            snip = sent[:max_snippet]

            for ex_m in exhibit_re.finditer(sent):
                referenced_exhibits.add(ex_m.group(1).upper())

            has_amount = bool(money_re.search(sent))
            if has_amount:
                total_amount_hits += 1
            has_citation = any(r.search(sent) for r in stat_res) or bool(exhibit_re.search(sent))
            if has_citation:
                total_citation_hits += 1

            dates_in_sent = _extract_dates_from_sentence(sent, cfg)
            has_date = len(dates_in_sent) > 0
            if dates_in_sent and len(raw_events) < max_events:
                iso_d, prec, dt_obj = dates_in_sent[0]
                doc_order_dates.append((dt_obj, iso_d, excerpt))
                ev_id = f"ev_{short_id(f'{record.doc_id}|{iso_d}|{sec.ordinal}|{excerpt}', grid=grid)}"
                raw_events.append(
                    (
                        dt_obj,
                        TimelineEvent(
                            event_id=ev_id,
                            doc_id=record.doc_id,
                            doc_title=record.title,
                            iso_date=iso_d,
                            precision=prec,
                            page_start=sec.page_start,
                            section_heading=sec.heading,
                            phase=_dominant_phase(sent_low, phase_lexicons),
                            activation_0_100=_compute_activation(sent, cfg, scale_max),
                            excerpt=excerpt,
                        ),
                    )
                )

            # Statement classification
            matched_class = ""
            for cls_name, patterns in stmt_rules.items():
                if any(r.search(sent) for r in patterns):
                    matched_class = cls_name
                    break
            if matched_class:
                statement_counts[matched_class] += 1
                if len(statements) < max_claims:
                    spec_bonus = int(consts.get("contradiction_specificity_bonus", 0))
                    spec_score = spec_bonus
                    if has_date:
                        spec_score += spec_bonus
                    if has_amount:
                        spec_score += spec_bonus
                    if has_citation:
                        spec_score += spec_bonus
                    st_id = f"st_{short_id(f'{record.doc_id}|{matched_class}|{sec.ordinal}|{excerpt}', grid=grid)}"
                    statements.append(
                        StatementRecord(
                            statement_id=st_id,
                            doc_id=record.doc_id,
                            doc_title=record.title,
                            statement_class=matched_class,
                            page_start=sec.page_start,
                            section_heading=sec.heading,
                            specificity_0_100=_clamp_score(float(spec_score), scale_max),
                            has_date=has_date,
                            has_amount=has_amount,
                            has_citation=has_citation,
                            excerpt=excerpt,
                        )
                    )

            # Deception & manipulation cue collection
            if any(r.search(sent) for r in free_res) and len(free_snippets) < max_ev_axis:
                free_snippets.append(f"[p.{sec.page_start}] {snip}")
            if any(r.search(sent) for r in charge_res) and len(charge_snippets) < max_ev_axis:
                charge_snippets.append(f"[p.{sec.page_start}] {snip}")
            if any(cue in sent_low for cue in evasion_cues) and len(evasion_snippets) < max_ev_axis:
                evasion_snippets.append(f"[p.{sec.page_start}] {snip}")
            if any(cue in sent_low for cue in urgency_cues) and len(urgency_snippets) < max_ev_axis:
                urgency_snippets.append(f"[p.{sec.page_start}] {snip}")
            if any(cue in sent_low for cue in false_cues) and len(false_info_snippets) < max_ev_axis:
                false_info_snippets.append(f"[p.{sec.page_start}] {snip}")

    sorted_events = [ev for _dt, ev in sorted(raw_events, key=lambda pair: (pair[0], pair[1].event_id))]
    timeline_span = (
        f"{sorted_events[0].iso_date} to {sorted_events[-1].iso_date}"
        if len(sorted_events) > 1
        else (sorted_events[0].iso_date if sorted_events else "undated")
    )

    # 4. Chronology anomalies (backward jumps in narrative order + large unexplained gaps in sorted timeline)
    anomalies: list[ChronologyAnomaly] = []
    idx = 0
    while idx + 1 < len(doc_order_dates) and len(anomalies) < max_ev_axis:
        dt_a, iso_a, _ex_a = doc_order_dates[idx]
        dt_b, iso_b, _ex_b = doc_order_dates[idx + 1]
        back_delta = (dt_a - dt_b).days
        if back_delta >= back_jump_days:
            sev = _clamp_score(
                float(back_delta) / float(max(1, int(consts.get("days_per_month_approx", 1)))),
                scale_max,
            )
            anomalies.append(
                ChronologyAnomaly(
                    anomaly_id=f"an_{short_id(f'{record.doc_id}|back|{iso_a}|{iso_b}', grid=grid)}",
                    doc_id=record.doc_id,
                    doc_title=record.title,
                    kind="narrative_date_regression",
                    earlier_date=iso_b,
                    later_date=iso_a,
                    delta_days=back_delta,
                    severity_0_100=sev,
                    summary=f"Document transitions backward from {iso_a} to {iso_b} ({back_delta} days).",
                    benign_alternative="Multi-witness binders and thematic sections routinely reset chronologically between exhibits or case studies.",
                )
            )
        idx += 1

    sorted_dts = sorted(dt for dt, _ev in raw_events)
    idx = 0
    while idx + 1 < len(sorted_dts) and len(anomalies) < max_ev_axis:
        gap_days = (sorted_dts[idx + 1] - sorted_dts[idx]).days
        if gap_days >= large_gap_days:
            sev = _clamp_score(
                float(gap_days) / float(max(1, int(consts.get("days_per_month_approx", 1)))),
                scale_max,
            )
            anomalies.append(
                ChronologyAnomaly(
                    anomaly_id=f"an_{short_id(f'{record.doc_id}|gap|{sorted_dts[idx]}|{sorted_dts[idx + 1]}', grid=grid)}",
                    doc_id=record.doc_id,
                    doc_title=record.title,
                    kind="large_temporal_gap",
                    earlier_date=sorted_dts[idx].strftime("%Y-%m-%d"),
                    later_date=sorted_dts[idx + 1].strftime("%Y-%m-%d"),
                    delta_days=gap_days,
                    severity_0_100=sev,
                    summary=f"Timeline jumps forward by {gap_days} days between {sorted_dts[idx]} and {sorted_dts[idx + 1]}.",
                    benign_alternative="Historical statutory citations or earlier precedent years often appear alongside current investigation events.",
                )
            )
        idx += 1

    # 5. Deception, False Info & Manipulation Indicators (0-100 + Benign Alternatives)
    mults = dec_cfg.get("scale_multipliers", {})
    benign_map = dec_cfg.get("benign_alternative_explanations", {})

    contradiction_pairs = min(len(free_snippets), len(charge_snippets))
    contradiction_score = (
        _clamp_score(
            float(mults.get("contradiction_base", 0))
            + float(contradiction_pairs) * float(mults.get("contradiction_per_pair", 0)),
            scale_max,
        )
        if contradiction_pairs > 0
        else 0
    )
    contradiction_ev = tuple((free_snippets[: max(1, max_ev_axis // int(consts.get("half_divisor", 1)))] + charge_snippets)[:max_ev_axis])

    evasion_hits = _count_lexicon_hits(full_lower, evasion_cues, full_word_counts)
    evasion_score = _density_score(evasion_hits, word_count, per_k, float(mults.get("evasion_density_mult", 1)), scale_max)

    urgency_hits = _count_lexicon_hits(full_lower, urgency_cues, full_word_counts)
    urgency_raw = _density_score(urgency_hits, word_count, per_k, float(mults.get("urgency_density_mult", 1)), scale_max)
    urgency_score = _clamp_score(
        (float(urgency_raw) + float(affective_profile.excitement_and_anticipation_0_100))
        / float(consts.get("half_divisor", 1))
        if urgency_hits > 0
        else 0.0,
        scale_max,
    )

    false_hits = _count_lexicon_hits(full_lower, false_cues, full_word_counts)
    false_score = _density_score(false_hits, word_count, per_k, float(mults.get("false_info_density_mult", 1)), scale_max)

    unclosed_exhibits = sorted(referenced_exhibits - heading_exhibits)
    sent_counts = Counter(all_sentences)
    duplicate_sentences = sum(cnt - 1 for cnt in sent_counts.values() if cnt > 1)
    dup_ratio = float(duplicate_sentences) / float(max(1, sentence_count))
    prov_score = _clamp_score(
        float(len(unclosed_exhibits)) * float(mults.get("missing_exhibit_per_item", 0))
        + dup_ratio * float(mults.get("boilerplate_repeat_mult", 0)) * float(scale_max),
        scale_max,
    )
    prov_snippets = tuple(
        [f"Referenced without matching section heading: Exhibit/Annex {tag}" for tag in unclosed_exhibits[:max_ev_axis]]
    )

    indicators = (
        IndicatorAssessment(
            indicator_name="internal_contradiction_indicator",
            score_0_100=contradiction_score,
            usable_floor_0_100=usable_floor,
            evidence_count=contradiction_pairs,
            evidence_snippets=contradiction_ev,
            benign_alternative_explanations=tuple(benign_map.get("internal_contradiction_indicator", [])),
        ),
        IndicatorAssessment(
            indicator_name="evasion_and_distancing_indicator",
            score_0_100=evasion_score,
            usable_floor_0_100=usable_floor,
            evidence_count=evasion_hits,
            evidence_snippets=tuple(evasion_snippets[:max_ev_axis]),
            benign_alternative_explanations=tuple(benign_map.get("evasion_and_distancing_indicator", [])),
        ),
        IndicatorAssessment(
            indicator_name="urgency_and_inducement_pressure_indicator",
            score_0_100=urgency_score,
            usable_floor_0_100=usable_floor,
            evidence_count=urgency_hits,
            evidence_snippets=tuple(urgency_snippets[:max_ev_axis]),
            benign_alternative_explanations=tuple(benign_map.get("urgency_and_inducement_pressure_indicator", [])),
        ),
        IndicatorAssessment(
            indicator_name="false_or_misleading_info_indicator",
            score_0_100=false_score,
            usable_floor_0_100=usable_floor,
            evidence_count=false_hits,
            evidence_snippets=tuple(false_info_snippets[:max_ev_axis]),
            benign_alternative_explanations=tuple(benign_map.get("false_or_misleading_info_indicator", [])),
        ),
        IndicatorAssessment(
            indicator_name="provenance_and_template_anomaly_indicator",
            score_0_100=prov_score,
            usable_floor_0_100=usable_floor,
            evidence_count=len(unclosed_exhibits) + duplicate_sentences,
            evidence_snippets=prov_snippets,
            benign_alternative_explanations=tuple(benign_map.get("provenance_and_template_anomaly_indicator", [])),
        ),
    )

    # 6. Fidelity vs. Realism Dual-Axis Evaluator (0-100 each)
    f_weights = fr_cfg.get("fidelity_weights_pct", {})
    r_weights = fr_cfg.get("realism_weights_pct", {})
    ideal_cit = float(fr_cfg.get("ideal_citation_density_per_k", 1))
    ideal_date = float(fr_cfg.get("ideal_date_density_per_k", 1))
    ideal_amt = float(fr_cfg.get("ideal_amount_density_per_k", 1))
    min_struct = int(fr_cfg.get("min_sections_for_complete_structure", 1))

    cit_density = (float(total_citation_hits) * float(per_k)) / float(max(1, word_count))
    exhibit_closure_ratio = (
        float(len(referenced_exhibits & heading_exhibits)) / float(len(referenced_exhibits))
        if referenced_exhibits
        else 1.0
    )
    f_citation = _clamp_score(
        (min(1.0, cit_density / ideal_cit) * float(scale_max) + exhibit_closure_ratio * float(scale_max))
        / float(consts.get("half_divisor", 1)),
        scale_max,
    )

    date_density = (float(len(raw_events)) * float(per_k)) / float(max(1, word_count))
    anomaly_ratio = float(len(anomalies)) / float(max(1, len(raw_events)))
    f_chronology = _clamp_score(
        min(1.0, date_density / ideal_date) * float(scale_max) * max(0.0, 1.0 - anomaly_ratio),
        scale_max,
    )

    amt_density = (float(total_amount_hits) * float(per_k)) / float(max(1, word_count))
    f_specificity = _clamp_score(
        (min(1.0, amt_density / ideal_amt) + min(1.0, date_density / ideal_date))
        * float(scale_max)
        / float(consts.get("half_divisor", 1)),
        scale_max,
    )

    # Note: investigative dossiers deliberately juxtapose claims vs facts; penalize unclosed template noise more than analytical citations
    f_consistency = _clamp_score(
        float(scale_max)
        - (float(prov_score) / float(consts.get("half_divisor", 1)))
        - (float(contradiction_score) / float(max(1, int(consts.get("arc_bucket_count", 1))))),
        scale_max,
    )

    active_phases = sum(1 for val in phase_scores.values() if val > 0)
    struct_ratio = min(1.0, float(len(record.sections)) / float(max(1, min_struct)))
    phase_span_bonus = min(
        float(scale_max),
        float(active_phases) * float(consts.get("phase_span_bonus_per_phase", 0)),
    )
    f_structure = _clamp_score(
        (struct_ratio * float(scale_max) + phase_span_bonus) / float(consts.get("half_divisor", 1)),
        scale_max,
    )
    if word_count == 0:
        f_citation = 0
        f_chronology = 0
        f_specificity = 0
        f_consistency = 0
        f_structure = 0

    fidelity_subscores = {
        "citation_and_exhibit_traceability": f_citation,
        "chronological_coherence": f_chronology,
        "quantitative_and_entity_specificity": f_specificity,
        "internal_consistency": f_consistency,
        "structural_completeness": f_structure,
    }
    f_w_total = max(1.0, sum(float(v) for v in f_weights.values()))
    fidelity_score = _clamp_score(
        sum(float(fidelity_subscores[k]) * float(f_weights.get(k, 0)) for k in fidelity_subscores) / f_w_total,
        scale_max,
    )

    # Realism subscores
    sent_cv = _compute_sentence_cv(all_sentences)
    cv_min = float(fr_cfg.get("ideal_sentence_cv_min", 0.0))
    cv_max = float(fr_cfg.get("ideal_sentence_cv_max", 1.0))
    min_sents_var = int(fr_cfg.get("min_sentences_for_variance", 1))
    if sentence_count < min_sents_var:
        r_rhythm = 0
    elif cv_min <= sent_cv <= cv_max:
        r_rhythm = scale_max
    elif sent_cv < cv_min:
        r_rhythm = _clamp_score((sent_cv / max(0.0, cv_min if cv_min > 0.0 else 1.0)) * float(scale_max), scale_max)
    else:
        r_rhythm = _clamp_score(max(0.0, 1.0 - (sent_cv - cv_max)) * float(scale_max), scale_max)

    active_affects = sum(1 for v in affect_scores.values() if v > 0)
    r_affect_dyn = _clamp_score(
        (float(active_affects) * float(consts.get("phase_span_bonus_per_phase", 0)) + float(activation_volatility) + float(overall_activation))
        / float(max(1, int(consts.get("half_divisor", 1)))),
        scale_max,
    )

    cliches = fr_cfg.get("synthetic_template_cliches", [])
    cliche_hits = _count_lexicon_hits(full_lower, cliches, full_word_counts)
    lived_cues = fr_cfg.get("conversational_and_lived_cues", [])
    lived_hits = sum(full_lower.count(str(c).lower()) for c in lived_cues)
    first_person_hits = statement_counts.get("direct_first_person_account", 0)
    r_natural = _clamp_score(
        float(lived_hits + first_person_hits) * float(consts.get("quote_bonus_per_hit", 1))
        - float(cliche_hits) * float(consts.get("cliche_penalty_per_hit", 1)),
        scale_max,
    )

    approx_hits = _count_lexicon_hits(full_lower, fr_cfg.get("approximation_and_recall_cues", []), full_word_counts)
    concrete_anchor = min(scale_max, f_specificity)
    approx_score = _clamp_score(float(approx_hits) * float(consts.get("approx_cue_bonus_per_hit", 1)), scale_max)
    r_granularity = _clamp_score(
        (float(concrete_anchor) + float(approx_score)) / float(consts.get("half_divisor", 1))
        if (concrete_anchor > 0 and approx_hits > 0)
        else float(approx_score) / float(consts.get("half_divisor", 1)),
        scale_max,
    )

    sec_lengths = [float(len(s.text)) for s in record.sections]
    sec_mean = (sum(sec_lengths) / float(len(sec_lengths))) if sec_lengths else 0.0
    sec_cv = (
        math.sqrt(sum((x - sec_mean) * (x - sec_mean) for x in sec_lengths) / float(len(sec_lengths))) / sec_mean
        if sec_mean > 0.0
        else 0.0
    )
    r_organic = _clamp_score(
        sec_cv * float(consts.get("section_cv_bonus_mult", 1))
        + (float(record.image_only_pages) / float(max(1, record.total_pages))) * float(consts.get("contradiction_specificity_bonus", 0)),
        scale_max,
    )
    if word_count == 0:
        r_rhythm = 0
        r_affect_dyn = 0
        r_natural = 0
        r_granularity = 0
        r_organic = 0

    realism_subscores = {
        "sentence_and_rhythm_variance": r_rhythm,
        "affective_arc_dynamism": r_affect_dyn,
        "linguistic_and_idiomatic_naturalness": r_natural,
        "recall_granularity_asymmetry": r_granularity,
        "organic_structural_imperfection": r_organic,
    }
    r_w_total = max(1.0, sum(float(v) for v in r_weights.values()))
    realism_score = _clamp_score(
        sum(float(realism_subscores[k]) * float(r_weights.get(k, 0)) for k in realism_subscores) / r_w_total,
        scale_max,
    )

    f_hi = int(cell.get("fidelity_high_threshold_0_100", 0))
    r_hi = int(cell.get("realism_high_threshold_0_100", 0))
    if fidelity_score >= f_hi and realism_score >= r_hi:
        quadrant = "high_fidelity_high_realism"
        diag = "Strong evidentiary grounding paired with natural human rhythm, affective variation, and lived detail."
    elif fidelity_score >= f_hi and realism_score < r_hi:
        quadrant = "high_fidelity_low_realism"
        diag = "Structurally rigorous and well-cited, but formal, procedural, or template-regular in voice."
    elif fidelity_score < f_hi and realism_score >= r_hi:
        quadrant = "low_fidelity_high_realism"
        diag = "Reads emotionally vivid and realistic, yet lacks dense date/exhibit closure or shows high unresolved gaps."
    else:
        quadrant = "low_fidelity_low_realism"
        diag = "Sparse text layer, image-only scan requiring OCR, or concise template stub."

    fidelity_realism = FidelityRealismAssessment(
        fidelity_0_100=fidelity_score,
        realism_0_100=realism_score,
        fidelity_realism_gap=fidelity_score - realism_score,
        quadrant=quadrant,
        fidelity_subscores=fidelity_subscores,
        realism_subscores=realism_subscores,
        synthetic_cliche_hits=cliche_hits,
        sentence_length_cv=round(sent_cv, int(consts.get("half_divisor", 1))),
        diagnostic_note=diag,
    )

    # Keep highest-specificity statements first
    ranked_statements = sorted(
        statements,
        key=lambda s: (-s.specificity_0_100, s.page_start, s.statement_id),
    )

    return DocumentNarrativeProfile(
        doc_id=record.doc_id,
        title=record.title,
        filename=record.filename,
        format_kind=record.format_kind,
        genre=record.genre,
        total_pages=record.total_pages,
        text_pages=record.text_pages,
        image_only_pages=record.image_only_pages,
        text_coverage_0_100=record.text_coverage_0_100,
        word_count=word_count,
        sentence_count=sentence_count,
        section_count=len(record.sections),
        redaction_marker_count=record.redaction_marker_count,
        dominant_arc_phase=dominant_phase,
        narrative_phase_scores_0_100=phase_scores,
        timeline_span=timeline_span,
        timeline_event_count=len(sorted_events),
        chronology_anomaly_count=len(anomalies),
        statement_counts=dict(statement_counts),
        affective_profile=affective_profile,
        indicators=indicators,
        fidelity_realism=fidelity_realism,
        timeline_events=tuple(sorted_events),
        chronology_anomalies=tuple(anomalies),
        key_statements=tuple(ranked_statements),
    )


def _build_challenge_scenarios_and_bits(
    profiles: list[DocumentNarrativeProfile],
    *,
    cfg: dict[str, Any],
    cell: dict[str, Any],
    grid: NodeGrid,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    max_challenges = int(cell.get("max_challenge_scenarios_generated", 0))
    max_bits = int(cell.get("max_intel_bits_emitted", 0))
    usable_floor = int(cell.get("usable_confidence_floor_0_100", 0))
    challenges: list[dict[str, Any]] = []
    bits: list[dict[str, Any]] = []

    for prof in profiles:
        if prof.word_count == 0:
            continue
        # Intel-compatible Narrative Bit (matches Teleion Intel Bit contract)
        if len(bits) < max_bits:
            top_ind = max(prof.indicators, key=lambda x: x.score_0_100)
            bit_id = f"bit_nar_{short_id(prof.doc_id, grid=grid)}"
            summary_text = (
                f"Document '{prof.title}' ({prof.genre}, {prof.word_count} words, timeline {prof.timeline_span}): "
                f"Fidelity {prof.fidelity_realism.fidelity_0_100}/100 vs Realism {prof.fidelity_realism.realism_0_100}/100 "
                f"({prof.fidelity_realism.quadrant}). Dominant narrative phase: {prof.dominant_arc_phase}; "
                f"dominant affect: {prof.affective_profile.dominant_affect} "
                f"(activation {prof.affective_profile.activation_level_0_100}/100, "
                f"excitement {prof.affective_profile.excitement_and_anticipation_0_100}/100). "
                f"Top indicator: {top_ind.indicator_name} ({top_ind.score_0_100}/100)."
            )
            bits.append(
                {
                    "id": bit_id,
                    "title": f"{prof.title} ({prof.genre})",
                    "text": summary_text,
                    "link": "",
                    "kind": "narrative_signal_profile",
                    "topic": prof.genre,
                    "level": max(prof.fidelity_realism.fidelity_0_100, prof.fidelity_realism.realism_0_100),
                    "at": prof.timeline_span,
                    "by": "session-org-brain.narrative_signals",
                    "short": prof.fidelity_realism.diagnostic_note,
                    "asked_as": [
                        f"What is the chronological timeline and affective arc of {prof.title}?",
                        f"How does {prof.title} score on fidelity vs realism and deception indicators?",
                    ],
                    "other_names": [prof.filename, prof.dominant_arc_phase, prof.fidelity_realism.quadrant],
                    "labels": [prof.genre, prof.fidelity_realism.quadrant, prof.affective_profile.dominant_affect],
                    "categories": ["narrative_intelligence", "timeline_and_signals", prof.genre],
                    "attributes": {
                        "fidelity_0_100": prof.fidelity_realism.fidelity_0_100,
                        "realism_0_100": prof.fidelity_realism.realism_0_100,
                        "activation_0_100": prof.affective_profile.activation_level_0_100,
                        "excitement_0_100": prof.affective_profile.excitement_and_anticipation_0_100,
                        "timeline_events": prof.timeline_event_count,
                        "chronology_anomalies": prof.chronology_anomaly_count,
                        "top_indicator": top_ind.indicator_name,
                        "top_indicator_score_0_100": top_ind.score_0_100,
                    },
                }
            )

        # Challenge scenarios for agent evaluation & training
        if len(challenges) < max_challenges:
            contradiction_ind = next(
                (i for i in prof.indicators if i.indicator_name == "internal_contradiction_indicator"),
                None,
            )
            if contradiction_ind and contradiction_ind.score_0_100 >= usable_floor:
                challenges.append(
                    {
                        "challenge_id": f"chg_con_{short_id(prof.doc_id, grid=grid)}",
                        "challenge_type": "contradiction_and_benign_alternative",
                        "doc_id": prof.doc_id,
                        "doc_title": prof.title,
                        "prompt": (
                            f"Review the extracted statements from '{prof.title}'. Identify the apparent conflict "
                            "between zero-fee/denial representations and concrete fee/deduction claims, assign a 0-100 "
                            "analog indicator level, and list at least two benign alternative explanations."
                        ),
                        "evidence_snippets": list(contradiction_ind.evidence_snippets),
                        "expected_signals": {
                            "indicator_score_0_100": contradiction_ind.score_0_100,
                            "requires_benign_alternatives": True,
                            "forbids_binary_guilt_label": True,
                        },
                    }
                )
        if len(challenges) < max_challenges and prof.timeline_event_count > 1:
            challenges.append(
                {
                    "challenge_id": f"chg_fr_{short_id(f'{prof.doc_id}|fr', grid=grid)}",
                    "challenge_type": "fidelity_vs_realism_calibration",
                    "doc_id": prof.doc_id,
                    "doc_title": prof.title,
                    "prompt": (
                        f"Evaluate '{prof.title}' ({prof.genre}) separately on structural evidentiary fidelity (0-100) "
                        "and ecological human realism (0-100). Explain whether high readability masks missing citations "
                        "or whether high structural fidelity reduces natural conversational realism."
                    ),
                    "expected_signals": {
                        "fidelity_0_100": prof.fidelity_realism.fidelity_0_100,
                        "realism_0_100": prof.fidelity_realism.realism_0_100,
                        "quadrant": prof.fidelity_realism.quadrant,
                        "activation_arc_0_100": list(prof.affective_profile.activation_arc_0_100),
                    },
                }
            )

    return (challenges[:max_challenges], bits[:max_bits])


def analyze_document_corpus(
    records: list[DocumentRecord],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> NarrativeIntelligenceReport:
    """Analyze a corpus of extracted documents for stories, timelines, feelings, signals, and fidelity vs realism."""
    active = grid if grid is not None else load_grid()
    cfg = load_narrative_signal_config()
    chosen_regime, cell = _resolve_ns_cell(cfg, regime)
    max_master_events = int(cell.get("max_cross_doc_timeline_events", 0))

    ordered = sorted(records, key=lambda r: (r.genre, r.filename, r.doc_id))
    profiles = [
        _analyze_single_document(rec, cfg=cfg, cell=cell, grid=active)
        for rec in ordered
    ]

    all_events: list[TimelineEvent] = []
    quad_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()
    ocr_needed = 0
    total_words = 0
    total_anomalies = 0
    total_statements = 0
    text_profiles: list[DocumentNarrativeProfile] = []

    for prof in profiles:
        quad_counts[prof.fidelity_realism.quadrant] += 1
        genre_counts[prof.genre] += 1
        total_words += prof.word_count
        total_anomalies += prof.chronology_anomaly_count
        total_statements += sum(prof.statement_counts.values())
        if prof.word_count == 0 or (prof.total_pages > 0 and prof.image_only_pages > prof.text_pages):
            ocr_needed += 1
        if prof.word_count > 0:
            text_profiles.append(prof)
        all_events.extend(prof.timeline_events)

    all_events.sort(key=lambda ev: (ev.iso_date, ev.doc_title, ev.event_id))
    master_timeline = tuple(all_events[:max_master_events])

    denom = float(max(1, len(text_profiles)))
    mean_fidelity = int(round(sum(p.fidelity_realism.fidelity_0_100 for p in text_profiles) / denom)) if text_profiles else 0
    mean_realism = int(round(sum(p.fidelity_realism.realism_0_100 for p in text_profiles) / denom)) if text_profiles else 0
    mean_activation = int(round(sum(p.affective_profile.activation_level_0_100 for p in text_profiles) / denom)) if text_profiles else 0

    challenges, bits = _build_challenge_scenarios_and_bits(profiles, cfg=cfg, cell=cell, grid=active)
    report_sha = canonical_sha256(
        {
            "regime": chosen_regime,
            "doc_hashes": [r.doc_sha256 for r in ordered],
            "mean_fidelity": mean_fidelity,
            "mean_realism": mean_realism,
            "timeline_count": len(all_events),
        }
    )

    return NarrativeIntelligenceReport(
        regime=chosen_regime,
        document_count=len(profiles),
        ocr_needed_document_count=ocr_needed,
        total_words=total_words,
        total_timeline_events=len(all_events),
        total_chronology_anomalies=total_anomalies,
        total_statements=total_statements,
        quadrant_counts=dict(sorted(quad_counts.items())),
        genre_counts=dict(sorted(genre_counts.items())),
        mean_fidelity_0_100=mean_fidelity,
        mean_realism_0_100=mean_realism,
        mean_activation_0_100=mean_activation,
        documents=tuple(profiles),
        master_timeline=master_timeline,
        challenge_scenarios=tuple(challenges),
        intel_bits=tuple(bits),
        report_sha256=report_sha,
    )


def analyze_sessions_as_narratives(
    sessions: list[CanonicalSession],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> NarrativeIntelligenceReport:
    """Adapt canonical sessions directly into DocumentRecords for narrative and signal analysis."""
    from .document_adapters import DocumentSection

    active = grid if grid is not None else load_grid()
    records: list[DocumentRecord] = []
    for sess in sorted(sessions, key=lambda s: (s.started_utc, s.session_id)):
        secs = tuple(
            DocumentSection(
                section_id=t.turn_id,
                ordinal=t.ordinal,
                heading=f"Turn {t.ordinal + 1} ({t.role})",
                role=t.role,
                page_start=t.ordinal + 1,
                page_end=t.ordinal + 1,
                text=t.text,
            )
            for t in sess.turns
            if t.text.strip()
        )
        joined = "\n\n".join(s.text for s in secs)
        scale_max = int(active.const("analog_scale_max"))
        records.append(
            DocumentRecord(
                doc_id=sess.session_id,
                source_path=sess.source_path,
                filename=Path(sess.source_path).name if sess.source_path else sess.session_id,
                format_kind=sess.adapter,
                genre=sess.workspace_hint or sess.harness_id,
                title=sess.title or sess.session_id,
                modified_utc=sess.ended_utc or sess.started_utc,
                size_bytes=len(joined.encode("utf-8")),
                total_pages=len(secs),
                text_pages=len(secs),
                image_only_pages=0,
                text_coverage_0_100=scale_max if secs else 0,
                char_count=len(joined),
                word_count=len(joined.split()),
                redaction_marker_count=0,
                redaction_integrity_0_100=scale_max,
                extraction_method="session_adapter",
                sections=secs,
                doc_sha256=sess.session_sha256,
            )
        )
    return analyze_document_corpus(records, grid=active, regime=regime)


def _render_narrative_markdown(report: NarrativeIntelligenceReport, cfg: dict[str, Any]) -> str:
    consts = cfg.get("constants", {})
    top_tl = int(consts.get("top_timeline_in_report", 0))
    top_st = int(consts.get("top_statements_in_report", 0))
    lines: list[str] = [
        "# Narrative, Timeline, Affective Signal, and Fidelity-vs-Realism Intelligence Report",
        "",
        f"- **Regime:** `{report.regime}`",
        f"- **Documents Analyzed:** `{report.document_count}` (`{report.ocr_needed_document_count}` mostly/fully image-only needing OCR)",
        f"- **Total Words Extracted:** `{report.total_words:,}`",
        f"- **Timeline Events Extracted:** `{report.total_timeline_events:,}` (`{report.total_chronology_anomalies}` chronological anomalies flagged)",
        f"- **Typed Statements and Claims:** `{report.total_statements:,}`",
        f"- **Corpus Mean Fidelity / Realism / Activation (0-100):** `{report.mean_fidelity_0_100}` / `{report.mean_realism_0_100}` / `{report.mean_activation_0_100}`",
        f"- **Report SHA-256:** `{report.report_sha256}`",
        "",
        "## 1. Fidelity vs. Realism Quadrant Breakdown",
        "",
        "| Quadrant | Count | Interpretation |",
        "| --- | ---: | --- |",
        f"| `high_fidelity_high_realism` | {report.quadrant_counts.get('high_fidelity_high_realism', 0)} | Strong evidentiary grounding plus natural human rhythm and affective dynamics |",
        f"| `high_fidelity_low_realism` | {report.quadrant_counts.get('high_fidelity_low_realism', 0)} | Structurally faithful and cited, but procedural, formal, or template-regular |",
        f"| `low_fidelity_high_realism` | {report.quadrant_counts.get('low_fidelity_high_realism', 0)} | Vivid and realistic voice, yet weak exhibit/date closure or high gap risk |",
        f"| `low_fidelity_low_realism` | {report.quadrant_counts.get('low_fidelity_low_realism', 0)} | Image-only scan needing OCR, sparse stub, or short boilerplate |",
        "",
        "## 2. Document Portfolio Matrix (Sorted by Word Count)",
        "",
        "| Document | Genre | Words | Text Cov | Fidelity | Realism | Gap (F-R) | Activation | Excitement | Distress | Top Indicator (0-100) | Timeline Span |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]

    ranked_docs = sorted(report.documents, key=lambda d: (-d.word_count, d.title))
    for doc in ranked_docs:
        top_ind = max(doc.indicators, key=lambda x: x.score_0_100)
        safe_title = doc.title.replace("|", "/")
        lines.append(
            f"| {safe_title} | `{doc.genre}` | {doc.word_count:,} | {doc.text_coverage_0_100}% | "
            f"{doc.fidelity_realism.fidelity_0_100} | {doc.fidelity_realism.realism_0_100} | "
            f"{doc.fidelity_realism.fidelity_realism_gap:+d} | {doc.affective_profile.activation_level_0_100} | "
            f"{doc.affective_profile.excitement_and_anticipation_0_100} | "
            f"{doc.affective_profile.distress_and_fear_0_100} | "
            f"`{top_ind.indicator_name}` ({top_ind.score_0_100}) | {doc.timeline_span} |"
        )

    lines.extend(["", "## 3. Highest-Signal Indicator Findings (With Benign Alternatives)", ""])
    indicator_rows: list[tuple[tuple[int, str, str], tuple[DocumentNarrativeProfile, IndicatorAssessment]]] = []
    for doc in ranked_docs:
        for ind in doc.indicators:
            if ind.score_0_100 > 0:
                sort_key = (-ind.score_0_100, doc.title, ind.indicator_name)
                indicator_rows.append((sort_key, (doc, ind)))
    indicator_rows.sort(key=lambda pair: pair[0])
    for _key, (doc, ind) in indicator_rows[:top_st]:
        lines.append(f"### {doc.title}: `{ind.indicator_name}` (`{ind.score_0_100}/100`, `{ind.evidence_count}` cues)")
        for snip in ind.evidence_snippets:
            lines.append(f"- Evidence: {snip}")
        for alt in ind.benign_alternative_explanations:
            lines.append(f"- Benign alternative: {alt}")
        lines.append("")

    lines.extend(["## 4. Cross-Document Master Timeline Highlights", ""])
    lines.append("| Date | Document | Page | Phase | Activation | Excerpt |")
    lines.append("| --- | --- | ---: | --- | ---: | --- |")
    for ev in report.master_timeline[:top_tl]:
        safe_ex = ev.excerpt.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {ev.iso_date} | {ev.doc_title.replace('|', '/')} | {ev.page_start} | "
            f"`{ev.phase}` | {ev.activation_0_100} | {safe_ex} |"
        )

    lines.extend(["", "## 5. Image-Only / Low-Text Coverage Documents Flagged for OCR", ""])
    ocr_docs = [d for d in ranked_docs if d.word_count == 0 or (d.total_pages > 0 and d.image_only_pages > d.text_pages)]
    if not ocr_docs:
        lines.append("- None. All documents have dense selectable text layers.")
    else:
        for doc in ocr_docs:
            lines.append(
                f"- `{doc.filename}` ({doc.format_kind}, {doc.total_pages} pages, "
                f"{doc.text_pages} text pages, {doc.image_only_pages} image-only pages, {doc.text_coverage_0_100}% coverage)"
            )
    return "\n".join(lines) + "\n"


def _render_narrative_explorer_html(report: NarrativeIntelligenceReport, cfg: dict[str, Any]) -> str:
    consts = cfg.get("constants", {})
    max_docs = int(consts.get("max_html_docs", 0))
    max_tl = int(consts.get("max_html_timeline_rows", 0))

    ranked = sorted(report.documents, key=lambda d: (-d.word_count, d.title))[:max_docs]
    payload = {
        "summary": {
            "regime": report.regime,
            "document_count": report.document_count,
            "ocr_needed": report.ocr_needed_document_count,
            "total_words": report.total_words,
            "total_timeline_events": report.total_timeline_events,
            "total_anomalies": report.total_chronology_anomalies,
            "mean_fidelity": report.mean_fidelity_0_100,
            "mean_realism": report.mean_realism_0_100,
            "mean_activation": report.mean_activation_0_100,
            "quadrant_counts": report.quadrant_counts,
        },
        "docs": [
            {
                "id": d.doc_id,
                "title": d.title,
                "genre": d.genre,
                "words": d.word_count,
                "coverage": d.text_coverage_0_100,
                "fidelity": d.fidelity_realism.fidelity_0_100,
                "realism": d.fidelity_realism.realism_0_100,
                "quadrant": d.fidelity_realism.quadrant,
                "diag": d.fidelity_realism.diagnostic_note,
                "phase": d.dominant_arc_phase,
                "affect": d.affective_profile.dominant_affect,
                "activation": d.affective_profile.activation_level_0_100,
                "excitement": d.affective_profile.excitement_and_anticipation_0_100,
                "distress": d.affective_profile.distress_and_fear_0_100,
                "anger": d.affective_profile.anger_and_indignation_0_100,
                "arc": list(d.affective_profile.activation_arc_0_100),
                "span": d.timeline_span,
                "indicators": [
                    {
                        "name": i.indicator_name,
                        "score": i.score_0_100,
                        "evidence": list(i.evidence_snippets),
                        "benign": list(i.benign_alternative_explanations),
                    }
                    for i in d.indicators
                ],
            }
            for d in ranked
        ],
        "timeline": [
            {
                "date": ev.iso_date,
                "doc": ev.doc_title,
                "page": ev.page_start,
                "phase": ev.phase,
                "act": ev.activation_0_100,
                "excerpt": ev.excerpt,
            }
            for ev in report.master_timeline[:max_tl]
        ],
    }
    safe_json = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    title_esc = html.escape("Narrative, Timeline, Affective Signal, and Fidelity-vs-Realism Explorer")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{title_esc}</title>
<style>
  :root {{ --bg:#f5f4ed; --card:#ffffff; --ink:#17253a; --muted:#566376; --accent:#1b365d; --line:#dedcd2; --hi:#0f766e; --warn:#b45309; --risk:#b91c1c; }}
  body {{ margin:0; font-family: Georgia, "Times New Roman", serif; background:var(--bg); color:var(--ink); }}
  header {{ padding:24px 32px; border-bottom:1px solid var(--line); background:#fff; }}
  h1 {{ margin:0 0 6px; font-size:24px; color:var(--accent); }}
  .sub {{ color:var(--muted); font-family: system-ui, sans-serif; font-size:14px; }}
  main {{ max-width:1280px; margin:0 auto; padding:24px; display:grid; gap:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; font-family:system-ui,sans-serif; }}
  .kpi .v {{ font-size:24px; font-weight:700; color:var(--accent); }}
  .kpi .k {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
  .grid2 {{ display:grid; grid-template-columns:1.1fr 1fr; gap:20px; }}
  @media (max-width:960px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; }}
  .panel h2 {{ margin:0 0 12px; font-size:18px; color:var(--accent); }}
  input, select {{ padding:8px 10px; border:1px solid var(--line); border-radius:6px; font-family:system-ui,sans-serif; font-size:13px; }}
  .controls {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px; }}
  table {{ width:100%; border-collapse:collapse; font-family:system-ui,sans-serif; font-size:13px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
  th {{ background:#faf9f5; color:var(--accent); position:sticky; top:0; }}
  .scroll {{ max-height:460px; overflow:auto; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; background:#eef2f7; color:var(--accent); }}
  .bar {{ height:8px; border-radius:4px; background:#e5e7eb; overflow:hidden; min-width:72px; }}
  .bar > span {{ display:block; height:100%; background:var(--accent); }}
  svg {{ width:100%; height:340px; background:#faf9f5; border:1px solid var(--line); border-radius:8px; }}
  .detail {{ font-family:system-ui,sans-serif; font-size:13px; line-height:1.5; }}
</style>
</head>
<body>
<header>
  <h1>{title_esc}</h1>
  <div class="sub">Offline interactive explorer for stories, timelines, feelings, activations, deception indicators with benign alternatives, and fidelity-vs-realism calibration.</div>
</header>
<main>
  <section class="kpis" id="kpis"></section>
  <section class="grid2">
    <div class="panel">
      <h2>Fidelity vs. Realism Quadrant Plot (0-100)</h2>
      <svg id="scatter" viewBox="0 0 560 340"></svg>
      <div class="sub" style="margin-top:8px">Click any point or table row to inspect its affective trajectory, activation arc, and indicators.</div>
    </div>
    <div class="panel">
      <h2>Selected Document Signal Profile</h2>
      <div id="detail" class="detail">Click a document in the scatter plot or table below to inspect full indicators and benign alternatives.</div>
    </div>
  </section>
  <section class="panel">
    <h2>Document Portfolio</h2>
    <div class="controls">
      <input id="q" placeholder="Filter documents by title, genre, phase, or affect..." style="flex:1;min-width:220px" />
      <select id="quadFilter"><option value="">All Quadrants</option><option value="high_fidelity_high_realism">High Fidelity + High Realism</option><option value="high_fidelity_low_realism">High Fidelity + Low Realism</option><option value="low_fidelity_high_realism">Low Fidelity + High Realism</option><option value="low_fidelity_low_realism">Low Fidelity + Low Realism</option></select>
    </div>
    <div class="scroll">
      <table><thead><tr><th>Document</th><th>Genre</th><th>Words</th><th>Fidelity</th><th>Realism</th><th>Activation</th><th>Excitement</th><th>Distress</th><th>Timeline</th></tr></thead><tbody id="docRows"></tbody></table>
    </div>
  </section>
  <section class="panel">
    <h2>Master Chronological Timeline</h2>
    <div class="controls"><input id="tlq" placeholder="Filter timeline events by date, document, phase, or text..." style="flex:1;min-width:220px" /></div>
    <div class="scroll">
      <table><thead><tr><th>Date</th><th>Document</th><th>Page</th><th>Phase</th><th>Activation</th><th>Excerpt</th></tr></thead><tbody id="tlRows"></tbody></table>
    </div>
  </section>
</main>
<script>
const DATA = {safe_json};
const kpis = [
  ["Documents", DATA.summary.document_count],
  ["Words Extracted", DATA.summary.total_words.toLocaleString()],
  ["Timeline Events", DATA.summary.total_timeline_events.toLocaleString()],
  ["Mean Fidelity", DATA.summary.mean_fidelity + "/100"],
  ["Mean Realism", DATA.summary.mean_realism + "/100"],
  ["Mean Activation", DATA.summary.mean_activation + "/100"],
  ["OCR-Flagged Docs", DATA.summary.ocr_needed]
];
document.getElementById("kpis").innerHTML = kpis.map(([k,v]) => `<div class="kpi"><div class="v">${{v}}</div><div class="k">${{k}}</div></div>`).join("");

function esc(s) {{ return String(s).replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c])); }}

function showDetail(d) {{
  const arcBars = (d.arc || []).map((v, i) => `<span class="badge">Seg ${{i+1}}: ${{v}}</span>`).join(" ");
  const inds = (d.indicators || []).map(ind => `
    <div style="margin:8px 0;padding:8px 10px;background:#faf9f5;border:1px solid #dedcd2;border-radius:6px">
      <strong>${{esc(ind.name)}}</strong>: <strong>${{ind.score}}/100</strong>
      <div style="margin-top:4px;color:#566376">${{(ind.benign || []).map(esc).join(" ")}}</div>
      ${{ind.evidence && ind.evidence.length ? `<ul style="margin:6px 0 0 18px">${{ind.evidence.slice(0,3).map(e => `<li>${{esc(e)}}</li>`).join("")}}</ul>` : ""}}
    </div>`).join("");
  document.getElementById("detail").innerHTML = `
    <h3 style="margin:0 0 6px;color:#1b365d">${{esc(d.title)}}</h3>
    <div><span class="badge">${{esc(d.genre)}}</span> <span class="badge">${{esc(d.quadrant)}}</span> <span class="badge">Phase: ${{esc(d.phase)}}</span> <span class="badge">Affect: ${{esc(d.affect)}}</span></div>
    <p style="margin:8px 0">${{esc(d.diag)}}</p>
    <div><strong>Fidelity:</strong> ${{d.fidelity}}/100 | <strong>Realism:</strong> ${{d.realism}}/100 | <strong>Activation:</strong> ${{d.activation}}/100 | <strong>Excitement:</strong> ${{d.excitement}}/100 | <strong>Distress:</strong> ${{d.distress}}/100</div>
    <div style="margin:8px 0"><strong>Activation Trajectory:</strong> ${{arcBars || "n/a"}}</div>
    <div class="scroll" style="max-height:210px">${{inds}}</div>`;
}}

function drawScatter(docs) {{
  const svg = document.getElementById("scatter");
  const padL = 46, padB = 34, padT = 18, padR = 18, W = 560 - padL - padR, H = 340 - padT - padB;
  const x = v => padL + (v / 100) * W;
  const y = v => padT + H - (v / 100) * H;
  const colors = {{ high_fidelity_high_realism:"#0f766e", high_fidelity_low_realism:"#1b365d", low_fidelity_high_realism:"#b45309", low_fidelity_low_realism:"#94a3b8" }};
  let out = `<line x1="${{x(60)}}" y1="${{padT}}" x2="${{x(60)}}" y2="${{padT+H}}" stroke="#cbd5e1" stroke-dasharray="4 4"/>`
          + `<line x1="${{padL}}" y1="${{y(55)}}" x2="${{padL+W}}" y2="${{y(55)}}" stroke="#cbd5e1" stroke-dasharray="4 4"/>`
          + `<rect x="${{padL}}" y="${{padT}}" width="${{W}}" height="${{H}}" fill="none" stroke="#94a3b8"/>`
          + `<text x="${{padL + W/2}}" y="330" text-anchor="middle" font-size="11" fill="#566376">Structural & Evidentiary Fidelity (0-100)</text>`
          + `<text x="14" y="${{padT + H/2}}" transform="rotate(-90 14 ${{padT + H/2}})" text-anchor="middle" font-size="11" fill="#566376">Ecological Realism (0-100)</text>`;
  docs.forEach((d, idx) => {{
    const r = Math.max(4, Math.min(11, Math.log10((d.words || 10) + 10) * 2.2));
    out += `<circle cx="${{x(d.fidelity).toFixed(1)}}" cy="${{y(d.realism).toFixed(1)}}" r="${{r.toFixed(1)}}" fill="${{colors[d.quadrant] || '#1b365d'}}" fill-opacity="0.78" stroke="#fff" stroke-width="1" style="cursor:pointer" data-idx="${{idx}}"><title>${{esc(d.title)}} (F=${{d.fidelity}}, R=${{d.realism}}, Act=${{d.activation}})</title></circle>`;
  }});
  svg.innerHTML = out;
  svg.querySelectorAll("circle").forEach(c => c.addEventListener("click", () => showDetail(docs[Number(c.dataset.idx)])));
}}

function renderDocs() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const qf = document.getElementById("quadFilter").value;
  const filtered = DATA.docs.filter(d => (!qf || d.quadrant === qf) && (!q || `${{d.title}} ${{d.genre}} ${{d.phase}} ${{d.affect}}`.toLowerCase().includes(q)));
  drawScatter(filtered);
  const tbody = document.getElementById("docRows");
  tbody.innerHTML = filtered.map((d, i) => `<tr style="cursor:pointer" data-i="${{i}}"><td><strong>${{esc(d.title)}}</strong></td><td><span class="badge">${{esc(d.genre)}}</span></td><td>${{d.words.toLocaleString()}}</td><td>${{d.fidelity}}<div class="bar"><span style="width:${{d.fidelity}}%"></span></div></td><td>${{d.realism}}<div class="bar"><span style="width:${{d.realism}}%"></span></div></td><td>${{d.activation}}</td><td>${{d.excitement}}</td><td>${{d.distress}}</td><td>${{esc(d.span)}}</td></tr>`).join("");
  tbody.querySelectorAll("tr").forEach(tr => tr.addEventListener("click", () => showDetail(filtered[Number(tr.dataset.i)])));
  if (filtered.length) showDetail(filtered[0]);
}}

function renderTimeline() {{
  const q = document.getElementById("tlq").value.trim().toLowerCase();
  const rows = DATA.timeline.filter(t => !q || `${{t.date}} ${{t.doc}} ${{t.phase}} ${{t.excerpt}}`.toLowerCase().includes(q));
  document.getElementById("tlRows").innerHTML = rows.map(t => `<tr><td><strong>${{esc(t.date)}}</strong></td><td>${{esc(t.doc)}}</td><td>${{t.page}}</td><td><span class="badge">${{esc(t.phase)}}</span></td><td>${{t.act}}</td><td>${{esc(t.excerpt)}}</td></tr>`).join("");
}}

document.getElementById("q").addEventListener("input", renderDocs);
document.getElementById("quadFilter").addEventListener("change", renderDocs);
document.getElementById("tlq").addEventListener("input", renderTimeline);
renderDocs();
renderTimeline();
</script>
</body>
</html>
"""


def export_narrative_pack(
    report: NarrativeIntelligenceReport,
    out_dir: str | Path,
    *,
    grid: NodeGrid | None = None,
) -> dict[str, str]:
    """Write Markdown report, master timeline, CSV matrix, JSON bundle, JSONL challenges & Bits, and HTML explorer."""
    active = grid if grid is not None else load_grid()
    cfg = load_narrative_signal_config()
    indent = int(active.const("json_indent"))
    target = Path(out_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    report_md = target / "NARRATIVE_INTELLIGENCE_REPORT.md"
    report_md.write_text(_render_narrative_markdown(report, cfg), encoding="utf-8")

    timeline_md = target / "MASTER_TIMELINE.md"
    tl_lines = [
        "# Cross-Document Master Chronological Timeline",
        "",
        "| Date | Document | Page | Section | Phase | Activation | Excerpt |",
        "| --- | --- | ---: | --- | --- | ---: | --- |",
    ]
    for ev in report.master_timeline:
        tl_lines.append(
            f"| {ev.iso_date} | {ev.doc_title.replace('|', '/')} | {ev.page_start} | "
            f"{ev.section_heading.replace('|', '/')} | `{ev.phase}` | {ev.activation_0_100} | "
            f"{ev.excerpt.replace('|', '/').replace('\\n', ' ')} |"
        )
    timeline_md.write_text("\n".join(tl_lines) + "\n", encoding="utf-8")

    csv_path = target / "FIDELITY_VS_REALISM_MATRIX.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "doc_id",
                "title",
                "filename",
                "format_kind",
                "genre",
                "total_pages",
                "text_pages",
                "image_only_pages",
                "text_coverage_0_100",
                "word_count",
                "fidelity_0_100",
                "realism_0_100",
                "fidelity_realism_gap",
                "quadrant",
                "dominant_arc_phase",
                "dominant_affect",
                "activation_0_100",
                "activation_volatility_0_100",
                "excitement_0_100",
                "distress_0_100",
                "anger_0_100",
                "timeline_events",
                "chronology_anomalies",
                "timeline_span",
            ]
        )
        for doc in sorted(report.documents, key=lambda d: (-d.word_count, d.title)):
            writer.writerow(
                [
                    doc.doc_id,
                    doc.title,
                    doc.filename,
                    doc.format_kind,
                    doc.genre,
                    doc.total_pages,
                    doc.text_pages,
                    doc.image_only_pages,
                    doc.text_coverage_0_100,
                    doc.word_count,
                    doc.fidelity_realism.fidelity_0_100,
                    doc.fidelity_realism.realism_0_100,
                    doc.fidelity_realism.fidelity_realism_gap,
                    doc.fidelity_realism.quadrant,
                    doc.dominant_arc_phase,
                    doc.affective_profile.dominant_affect,
                    doc.affective_profile.activation_level_0_100,
                    doc.affective_profile.activation_volatility_0_100,
                    doc.affective_profile.excitement_and_anticipation_0_100,
                    doc.affective_profile.distress_and_fear_0_100,
                    doc.affective_profile.anger_and_indignation_0_100,
                    doc.timeline_event_count,
                    doc.chronology_anomaly_count,
                    doc.timeline_span,
                ]
            )

    json_path = target / "narrative_intelligence.json"
    json_path.write_text(json.dumps(report.to_dict(), indent=indent, sort_keys=True), encoding="utf-8")

    challenges_path = target / "narrative_challenge_benchmark.jsonl"
    challenges_path.write_text(
        "\n".join(json.dumps(ch, sort_keys=True) for ch in report.challenge_scenarios) + ("\n" if report.challenge_scenarios else ""),
        encoding="utf-8",
    )

    bits_path = target / "narrative_bits.jsonl"
    bits_path.write_text(
        "\n".join(json.dumps(bit, sort_keys=True) for bit in report.intel_bits) + ("\n" if report.intel_bits else ""),
        encoding="utf-8",
    )

    html_path = target / "narrative_explorer.html"
    html_path.write_text(_render_narrative_explorer_html(report, cfg), encoding="utf-8")

    return {
        "narrative_report_md": str(report_md),
        "master_timeline_md": str(timeline_md),
        "fidelity_realism_csv": str(csv_path),
        "narrative_json": str(json_path),
        "narrative_challenges_jsonl": str(challenges_path),
        "narrative_bits_jsonl": str(bits_path),
        "narrative_explorer_html": str(html_path),
    }
