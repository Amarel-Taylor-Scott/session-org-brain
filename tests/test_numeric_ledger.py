"""Tests for universal numeric ledger, hybrid section retrieval, reasoning-token handling, and variation matrix."""

from __future__ import annotations

from session_org_brain.document_adapters import DocumentRecord, DocumentSection
from session_org_brain.investigation_eval import InvestigationScenario, load_investigation_eval_config
from session_org_brain.numeric_ledger import (
    HybridSectionRetriever,
    expand_variation_matrix,
    extract_numeric_ledger,
    format_retrieved_context,
    summarize_valuation_bundle,
)


def _sample_docs() -> list[DocumentRecord]:
    doc_a = DocumentRecord(
        doc_id="doc_alpha",
        source_path="alpha.txt",
        filename="alpha.txt",
        format_kind="txt",
        genre="dossier",
        title="Alpha Operational Audit",
        modified_utc="2026-12-25T00:00:00Z",
        size_bytes=512,
        total_pages=2,
        text_pages=2,
        image_only_pages=0,
        text_coverage_0_100=100,
        char_count=300,
        word_count=80,
        redaction_marker_count=0,
        redaction_integrity_0_100=100,
        extraction_method="text",
        sections=(
            DocumentSection(
                section_id="sec_a0",
                ordinal=0,
                heading="Page 1 Overview",
                role="body",
                page_start=1,
                page_end=1,
                text="In 2016 the statutory cap was HK$500 while the fee collected reached HK$12,000 plus a PHP 25,000 processing charge.",
            ),
            DocumentSection(
                section_id="sec_a1",
                ordinal=1,
                heading="Page 2 Sanctions",
                role="body",
                page_start=2,
                page_end=2,
                text="On 2017-07-03 the tribunal imposed a fine of HK$10,000 and ordered a refund of HK$4,000 after remittance transfers of HK$3,795,217.",
            ),
        ),
        doc_sha256="aaa",
    )
    doc_b = DocumentRecord(
        doc_id="doc_beta",
        source_path="beta.txt",
        filename="beta.txt",
        format_kind="txt",
        genre="dossier",
        title="Beta Linked Record",
        modified_utc="2026-12-25T00:00:00Z",
        size_bytes=256,
        total_pages=1,
        text_pages=1,
        image_only_pages=0,
        text_coverage_0_100=100,
        char_count=150,
        word_count=40,
        redaction_marker_count=0,
        redaction_integrity_0_100=100,
        extraction_method="text",
        sections=(
            DocumentSection(
                section_id="sec_b0",
                ordinal=0,
                heading="Linked Appendix",
                role="body",
                page_start=1,
                page_end=1,
                text="Cross-referenced tribunal transfer of US$50,000 linked to the 2017 audit and KSh 153,000 corridor fee.",
            ),
        ),
        doc_sha256="bbb",
    )
    return [doc_a, doc_b]


def test_numeric_ledger_extraction_and_valuation_bundle() -> None:
    docs = _sample_docs()
    entries = extract_numeric_ledger(docs[0])
    assert len(entries) >= 5
    currencies = {e.currency_code for e in entries}
    assert "HKD" in currencies
    assert "PHP" in currencies

    summary = summarize_valuation_bundle("bundle_test", "Synthetic Bundle", docs)
    assert summary.doc_count == 2
    assert summary.unique_entry_count >= 7
    assert "USD" in summary.currency_native_totals
    assert "KES" in summary.currency_native_totals
    assert summary.exposure_low_usd > 0.0
    assert summary.exposure_high_usd >= summary.exposure_base_usd >= summary.exposure_low_usd
    assert summary.cap_overage_multiple is not None and summary.cap_overage_multiple > 10.0


def test_hybrid_section_retriever_window_and_graph_hop() -> None:
    docs = _sample_docs()
    retriever = HybridSectionRetriever(docs)
    hits_all = retriever.query("tribunal fine refund remittance 2017", seed_doc_ids={"doc_alpha"})
    assert hits_all
    assert hits_all[0].section_heading == "Page 2 Sanctions"
    assert any(h.graph_hop_linked for h in hits_all)
    ctx = format_retrieved_context(hits_all, reverse_order=True)
    assert "[GRAPH_HOP]" in ctx

    hits_pre2016 = retriever.query("statutory cap fee 2016 fine", max_year=2016)
    assert all("2017" not in h.text for h in hits_pre2016)


def test_variation_matrix_and_reasoning_regime() -> None:
    cfg = load_investigation_eval_config()
    assert "reasoning_audit" in cfg["regimes"]
    assert cfg["regimes"]["reasoning_audit"]["max_output_tokens"] >= 2048

    base = InvestigationScenario(
        scenario_id="sc_base_1",
        case_id="C1",
        case_title="Synthetic Base",
        window_type="W1_end_to_end_dossier",
        window_label="Full Arc",
        title="Base Audit",
        system_prompt="Be disciplined.",
        user_prompt="Inspect records.",
        context_excerpt="excerpt",
        required_facts=("hk$10,000",),
        required_signals=("benign|alternative",),
    )
    variants = expand_variation_matrix([base])
    assert len(variants) == 9
    assert len({v.scenario_id for v in variants}) == 9
    assert any("stance_opposing_rebuttal" in v.tags for v in variants)
    assert any("pert_distractor_injected" in v.tags for v in variants)
