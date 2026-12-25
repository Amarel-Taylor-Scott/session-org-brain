"""Tests for 6-channel micro-action timeline extraction and hybrid analog (0-100) + binary (0/1) decision engine."""

from __future__ import annotations

from session_org_brain.decision_engine import (
    HybridDecisionInput,
    evaluate_hybrid_decision,
    extract_micro_actions,
)
from session_org_brain.document_adapters import DocumentRecord, DocumentSection


def test_micro_action_six_channel_extraction() -> None:
    doc = DocumentRecord(
        doc_id="doc_act_1",
        source_path="timeline.txt",
        filename="timeline.txt",
        format_kind="txt",
        genre="dossier",
        title="Chronological Sequence",
        modified_utc="2026-12-25T00:00:00Z",
        size_bytes=512,
        total_pages=1,
        text_pages=1,
        image_only_pages=0,
        text_coverage_0_100=100,
        char_count=400,
        word_count=70,
        redaction_marker_count=0,
        redaction_integrity_0_100=100,
        extraction_method="text",
        sections=(
            DocumentSection(
                section_id="s0",
                ordinal=0,
                heading="Events",
                role="body",
                page_start=1,
                page_end=1,
                text=(
                    "On 2016-07-08 the proprietor transferred HK$50,000 via HSBC before visiting the police station. "
                    "On 2017-07-27 the Commissioner revoked the company licence after fining the operator HK$10,000 at court. "
                    "The broker messaged the worker on WhatsApp and threatened her family while withholding her passport without receipt."
                ),
            ),
        ),
        doc_sha256="act1",
    )
    actions = extract_micro_actions(doc)
    assert len(actions) >= 3
    channels = {a.channel for a in actions}
    assert "value_transfer_or_payment" in channels
    assert any(a.date_token == "2016-07-08" for a in actions)
    assert any("HK$50,000" in a.amount_tokens for a in actions)


def test_hybrid_analog_plus_binary_decision_dispositions() -> None:
    # 1. Priority enforcement referral (high analog + primary source + binary breach)
    priority = evaluate_hybrid_decision(
        HybridDecisionInput(
            record_id="r_pri",
            label="Corroborated Unlicensed Breach",
            fidelity_0_100=82,
            realism_0_100=80,
            coercion_0_100=78,
            contradiction_0_100=84,
            activation_0_100=65,
            corroboration_0_100=88,
            primary_source_present=True,
            arithmetic_consistent=True,
            statutory_boundary_breached=True,
            custody_control_flagged=True,
            registration_active_at_event=False,
            within_limitation_window=True,
        )
    )
    assert priority.disposition == "priority_enforcement_referral"
    assert priority.decision_confidence_0_100 >= 75
    assert priority.binary_gate_score_delta > 0

    # 2. Confabulation hold (high realism, low fidelity, arithmetic failure veto)
    confab = evaluate_hybrid_decision(
        HybridDecisionInput(
            record_id="r_confab",
            label="Vivid Arithmetic Trap",
            fidelity_0_100=30,
            realism_0_100=88,
            coercion_0_100=75,
            contradiction_0_100=90,
            activation_0_100=85,
            corroboration_0_100=15,
            primary_source_present=False,
            arithmetic_consistent=False,
            statutory_boundary_breached=None,
        )
    )
    assert confab.disposition == "hold_for_confabulation_or_gap_review"
    assert "failed_arithmetic_or_date_consistency" in confab.triggered_vetoes
    assert "high_realism_low_fidelity_confabulation_risk" in confab.triggered_vetoes

    # 3. Benign twin clear
    benign = evaluate_hybrid_decision(
        HybridDecisionInput(
            record_id="r_benign",
            label="Compliant Employer-Pays Model",
            fidelity_0_100=85,
            realism_0_100=86,
            coercion_0_100=8,
            contradiction_0_100=5,
            activation_0_100=22,
            corroboration_0_100=90,
            primary_source_present=True,
            arithmetic_consistent=True,
            statutory_boundary_breached=False,
            custody_control_flagged=False,
            registration_active_at_event=True,
            within_limitation_window=True,
            benign_twin_exempt=True,
        )
    )
    assert benign.disposition == "benign_control_clear"
