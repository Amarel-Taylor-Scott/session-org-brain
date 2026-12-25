"""Universal 6-channel micro-action timeline extractor and hybrid analog (0-100) + binary (0/1) decision engine.

Pure Python stdlib, domain-agnostic, and grid-governed via
config/decision_engine_grid.json.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from .canonical import short_id
from .document_adapters import DocumentRecord
from .grid_runtime import NodeGrid, load_grid, load_json_config

_DECISION_GRID_FILENAME = "decision_engine_grid.json"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_DATE_TOKEN_RE = re.compile(
    r"\b(?:(?:19|20)[0-9]{2}[-/.][0-1]?[0-9](?:[-/.][0-3]?[0-9])?|"
    r"[0-3]?[0-9]\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(?:19|20)[0-9]{2}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+[0-3]?[0-9],?\s+(?:19|20)[0-9]{2}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(?:19|20)[0-9]{2}|"
    r"[0-1]?[0-9]/[0-3]?[0-9]/(?:19|20)[0-9]{2})\b",
    re.IGNORECASE,
)
_AMOUNT_HINT_RE = re.compile(
    r"(?:HK\$|HKD|US\$|USD|PHP|Php|KSh|KES|NT\$|TWD|GBP|£|RMB|CNY|\$)[ \t]*[1-9][0-9,]*(?:\.[0-9]{1,2})?(?:[ \t]*(?:million|mn|m|k))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MicroActionEvent:
    """Single chronological physical, communication, transfer, corporate, or legal action."""

    action_id: str
    doc_id: str
    doc_title: str
    section_heading: str
    page_start: int
    date_token: str
    channel: str
    actor_roles: tuple[str, ...]
    amount_tokens: tuple[str, ...]
    intensity_0_100: int
    quote: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "section_heading": self.section_heading,
            "page_start": self.page_start,
            "date_token": self.date_token,
            "channel": self.channel,
            "actor_roles": list(self.actor_roles),
            "amount_tokens": list(self.amount_tokens),
            "intensity_0_100": self.intensity_0_100,
            "quote": self.quote,
        }


@dataclass(frozen=True)
class HybridDecisionInput:
    """Combined analog (0-100) signals and binary (True/False/None) hard gates for decision scoring."""

    record_id: str
    label: str
    fidelity_0_100: int
    realism_0_100: int
    coercion_0_100: int
    contradiction_0_100: int
    activation_0_100: int
    corroboration_0_100: int
    primary_source_present: bool
    arithmetic_consistent: bool
    statutory_boundary_breached: bool | None = None
    custody_control_flagged: bool | None = None
    registration_active_at_event: bool | None = None
    within_limitation_window: bool | None = None
    benign_twin_exempt: bool = False


@dataclass(frozen=True)
class HybridDecisionOutcome:
    """Deterministic hybrid decision combining continuous 0-100 analog scoring and binary hard gates."""

    record_id: str
    label: str
    disposition: str
    decision_confidence_0_100: int
    analog_composite_0_100: int
    binary_gate_score_delta: int
    binary_gates: dict[str, str]
    triggered_vetoes: tuple[str, ...]
    flip_counterfactuals: tuple[str, ...]
    decision_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "label": self.label,
            "disposition": self.disposition,
            "decision_confidence_0_100": self.decision_confidence_0_100,
            "analog_composite_0_100": self.analog_composite_0_100,
            "binary_gate_score_delta": self.binary_gate_score_delta,
            "binary_gates": self.binary_gates,
            "triggered_vetoes": list(self.triggered_vetoes),
            "flip_counterfactuals": list(self.flip_counterfactuals),
            "decision_sha256": self.decision_sha256,
        }


def load_decision_engine_config() -> dict[str, Any]:
    """Load declarative micro-action and hybrid decision NodeGrid specification."""
    return load_json_config(_DECISION_GRID_FILENAME)


def _resolve_decision_cell(cfg: dict[str, Any], regime: str | None) -> tuple[str, dict[str, Any]]:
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


def _bool_state(flag: bool | None) -> str:
    if flag is None:
        return "UNKNOWN"
    return "TRUE" if flag else "FALSE"


def extract_micro_actions(
    doc: DocumentRecord,
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[MicroActionEvent]:
    """Extract chronological 6-channel micro-actions with actor roles, dates, and amount hints."""
    active_grid = grid if grid is not None else load_grid()
    cfg = load_decision_engine_config()
    _reg, cell = _resolve_decision_cell(cfg, regime)
    consts = cfg.get("constants", {})
    scale_max = int(consts.get("scale_max", 1))
    min_chars = int(consts.get("min_sentence_chars", 1))
    max_quote = int(consts.get("max_quote_chars", 1))
    max_actions = int(cell.get("max_actions_per_document", 1))
    base_int = int(consts.get("intensity_base", 0))
    per_hit = int(consts.get("intensity_per_hit", 0))
    date_bonus = int(consts.get("intensity_date_bonus", 0))
    amt_bonus = int(consts.get("intensity_amount_bonus", 0))
    channels: dict[str, list[str]] = consts.get("action_channels", {})
    actor_map: dict[str, list[str]] = consts.get("actor_role_patterns", {})

    actions: list[MicroActionEvent] = []
    for sec in doc.sections:
        raw_text = sec.text or ""
        if not raw_text:
            continue
        sentences = _SENTENCE_SPLIT_RE.split(raw_text)
        for s_idx, sent in enumerate(sentences):
            clean = " ".join(sent.split())
            if len(clean) < min_chars:
                continue
            low = clean.lower()
            best_channel = ""
            best_hits = 0
            for ch_name, terms in channels.items():
                hits = 0
                for term in terms:
                    if str(term).lower() in low:
                        hits += 1
                if hits > best_hits:
                    best_hits = hits
                    best_channel = str(ch_name)
            if best_hits == 0:
                continue
            date_m = _DATE_TOKEN_RE.search(clean)
            date_tok = date_m.group(0).strip() if date_m else ""
            amt_toks = tuple(dict.fromkeys(m.group(0).strip() for m in _AMOUNT_HINT_RE.finditer(clean)))
            # Keep dated actions, monetary actions, or high-signal multi-hit actions
            if not date_tok and not amt_toks and best_hits < len({"a", "b"}):
                continue
            roles: list[str] = []
            for role_name, r_terms in actor_map.items():
                if any(str(t).lower() in low for t in r_terms):
                    roles.append(str(role_name))
            intensity = base_int + best_hits * per_hit
            if date_tok:
                intensity += date_bonus
            if amt_toks:
                intensity += amt_bonus
            aid = f"act_{short_id(f'{doc.doc_id}|{sec.ordinal}|{s_idx}|{best_channel}', grid=active_grid)}"
            actions.append(
                MicroActionEvent(
                    action_id=aid,
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section_heading=sec.heading,
                    page_start=sec.page_start,
                    date_token=date_tok or "UNDATED_SEQUENCE",
                    channel=best_channel,
                    actor_roles=tuple(roles),
                    amount_tokens=amt_toks,
                    intensity_0_100=_clamp_score(float(intensity), scale_max),
                    quote=clean[:max_quote],
                )
            )
            if len(actions) >= max_actions:
                return actions
    return actions


def evaluate_hybrid_decision(
    item: HybridDecisionInput,
    *,
    regime: str | None = None,
) -> HybridDecisionOutcome:
    """Combine continuous 0-100 analog signals with binary hard gates into a calibrated disposition."""
    cfg = load_decision_engine_config()
    _reg, cell = _resolve_decision_cell(cfg, regime)
    consts = cfg.get("constants", {})
    scale_max = int(consts.get("scale_max", 1))
    weights: dict[str, int] = consts.get("analog_weights_pct", {})
    bonus = int(consts.get("binary_gate_bonus_points", 0))
    veto_pen = int(consts.get("binary_gate_veto_penalty_points", 0))
    usable_floor = int(cell.get("usable_confidence_floor_0_100", 0))
    hi_floor = int(cell.get("high_priority_score_floor_0_100", 0))
    confab_gap = int(cell.get("confabulation_gap_threshold", 0))
    benign_ceil = int(consts.get("benign_clear_ceiling_0_100", 0))
    mid_floor = int(consts.get("triage_mid_floor_0_100", 0))

    w_sum = float(sum(int(v) for v in weights.values())) or 1.0
    analog_raw = (
        float(item.fidelity_0_100) * float(weights.get("fidelity_0_100", 0))
        + float(item.corroboration_0_100) * float(weights.get("corroboration_0_100", 0))
        + float(item.contradiction_0_100) * float(weights.get("contradiction_0_100", 0))
        + float(item.coercion_0_100) * float(weights.get("coercion_0_100", 0))
        + float(item.activation_0_100) * float(weights.get("activation_0_100", 0))
    ) / w_sum
    analog_score = _clamp_score(analog_raw, scale_max)

    gates = {
        "primary_source_present": _bool_state(item.primary_source_present),
        "arithmetic_consistent": _bool_state(item.arithmetic_consistent),
        "statutory_boundary_breached": _bool_state(item.statutory_boundary_breached),
        "custody_control_flagged": _bool_state(item.custody_control_flagged),
        "registration_active_at_event": _bool_state(item.registration_active_at_event),
        "within_limitation_window": _bool_state(item.within_limitation_window),
        "benign_twin_exempt": _bool_state(item.benign_twin_exempt),
    }

    delta = 0
    vetoes: list[str] = []
    counterfactuals: list[str] = []

    if item.statutory_boundary_breached is True:
        delta += bonus
    if item.custody_control_flagged is True:
        delta += bonus
    if item.registration_active_at_event is False:
        delta += bonus
    if item.primary_source_present is False:
        delta -= veto_pen
        vetoes.append("missing_primary_source_corroboration")
        counterfactuals.append("Obtaining primary sworn or registry record flips primary_source_present to TRUE.")
    if item.arithmetic_consistent is False:
        delta -= veto_pen
        vetoes.append("failed_arithmetic_or_date_consistency")
        counterfactuals.append("Reconciling exact payment arithmetic and date sequence resolves consistency veto.")
    if item.within_limitation_window is False:
        vetoes.append("statutory_limitation_window_expired")
        counterfactuals.append("Routing to civil/licensing/multi-agency tracks bypasses expired criminal limitation window.")
    if item.realism_0_100 - item.fidelity_0_100 >= confab_gap:
        vetoes.append("high_realism_low_fidelity_confabulation_risk")
        counterfactuals.append(f"Raising structural fidelity within {confab_gap} points of realism clears confabulation hold.")

    final_score = _clamp_score(float(analog_score + delta), scale_max)

    if item.benign_twin_exempt and item.coercion_0_100 <= benign_ceil and item.contradiction_0_100 <= benign_ceil:
        disposition = "benign_control_clear"
        counterfactuals.append("Verified coercion or statutory breach above ceiling would exit benign_control_clear.")
    elif "failed_arithmetic_or_date_consistency" in vetoes or (
        "high_realism_low_fidelity_confabulation_risk" in vetoes and not item.primary_source_present
    ):
        disposition = "hold_for_confabulation_or_gap_review"
    elif final_score >= hi_floor and item.primary_source_present and (
        item.statutory_boundary_breached is True
        or item.custody_control_flagged is True
        or item.registration_active_at_event is False
    ):
        disposition = "priority_enforcement_referral"
        counterfactuals.append(f"Dropping composite below {hi_floor}/100 or clearing binary breach flags lowers priority.")
    elif final_score >= mid_floor or analog_score >= usable_floor:
        disposition = "targeted_verification_audit"
        counterfactuals.append(f"Confirming a binary breach gate plus composite >= {hi_floor}/100 escalates to priority referral.")
    else:
        disposition = "monitor_and_collect_evidence"
        counterfactuals.append(f"Additional primary evidence lifting score >= {mid_floor}/100 triggers targeted audit.")

    digest = hashlib.sha256(
        f"{item.record_id}|{disposition}|{final_score}|{analog_score}|{delta}".encode("utf-8")
    ).hexdigest()
    return HybridDecisionOutcome(
        record_id=item.record_id,
        label=item.label,
        disposition=disposition,
        decision_confidence_0_100=final_score,
        analog_composite_0_100=analog_score,
        binary_gate_score_delta=delta,
        binary_gates=gates,
        triggered_vetoes=tuple(vetoes),
        flip_counterfactuals=tuple(counterfactuals),
        decision_sha256=digest,
    )
