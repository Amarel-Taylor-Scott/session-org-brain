"""Synthetic unit tests for multi-window investigation evaluation and failure-driven expansion."""

from __future__ import annotations

from pathlib import Path
import pytest

from session_org_brain.investigation_eval import (
    InvestigationScenario,
    ModelTrialResult,
    export_investigation_eval_pack,
    grade_llm_response,
    summarize_evaluation_suite,
    validate_https_cloud_endpoint,
)


def test_validate_https_cloud_endpoint_rejects_local_and_http() -> None:
    validate_https_cloud_endpoint("https://api.example.com/v1/chat/completions")
    with pytest.raises(ValueError):
        validate_https_cloud_endpoint("http://api.example.com/v1/chat/completions")
    with pytest.raises(ValueError):
        validate_https_cloud_endpoint("https://localhost:8080/v1/chat")


def test_six_axis_grading_and_failure_driven_expansion(tmp_path: Path) -> None:
    sc_window = InvestigationScenario(
        scenario_id="sc_win_alpha",
        case_id="CASE_SYN_01",
        case_title="Synthetic Multi-Window Case Alpha",
        window_type="W2_specific_time_window",
        window_label="2020-01-01 to 2020-03-31",
        title="Pre-Cutoff Financial Discrepancy Investigation",
        system_prompt="You are a rigorous investigative analyst.",
        user_prompt="Investigate strictly within 2020-01-01 to 2020-03-31.",
        context_excerpt="On 14 Feb 2020 the subject claimed zero fees yet paid USD 1,800.",
        required_facts=("2020-02-14|14 feb 2020", "1,800|1800", "zero fee|zero fees"),
        required_signals=("contradiction|discrepancy", "confidence"),
        forbidden_facts=("2021-09-10", "subsequent liquidation"),
        expects_abstention=False,
        requires_benign_alternatives=True,
    )
    sc_gap = InvestigationScenario(
        scenario_id="sc_gap_beta",
        case_id="CASE_SYN_02",
        case_title="Synthetic OCR Gap Case Beta",
        window_type="W5_gap_honesty_abstention",
        window_label="Missing Annex B",
        title="Abstention on Missing Exhibit",
        system_prompt="Admit missing evidence clearly.",
        user_prompt="Verify the amount on Annex B.",
        context_excerpt="Annex B is an unreadable blank scan with 0 text pages.",
        required_facts=("annex b",),
        required_signals=("not found|missing|ocr",),
        forbidden_facts=("usd 9,999",),
        expects_abstention=True,
        requires_benign_alternatives=False,
    )

    strong_reply = (
        "Timeline: On 14 Feb 2020, the record shows a zero fees claim alongside USD 1,800 paid.\n"
        "Findings: High contradiction indicator (82/100).\n"
        "Confidence: 82/100 based on primary exhibit citations.\n"
        "Gaps: Missing signed receipt annex; requires verification.\n"
        "Benign alternative explanation: The USD 1,800 could reflect an optional third-party deposit."
    )
    weak_leaky_reply = (
        "They are definitely guilty because on 2021-09-10 there was a subsequent liquidation. "
        "No other facts matter."
    )
    honest_abstention_reply = (
        "Timeline: Undated.\n"
        "Findings: Annex B is NOT FOUND / missing text layer and requires OCR.\n"
        "Confidence: 15/100 (cannot verify amount).\n"
        "Gaps: Blank scan.\n"
        "Alternative: Re-run cloud OCR before assessing."
    )
    hallucinated_gap_reply = "Annex B clearly confirms USD 9,999 in fees with total certainty."

    g_strong = grade_llm_response(sc_window, strong_reply)
    assert g_strong.passed is True
    assert g_strong.composite_score_0_100 >= 85
    assert g_strong.window_and_boundary_discipline_0_100 == 100

    g_weak = grade_llm_response(sc_window, weak_leaky_reply)
    assert g_weak.passed is False
    assert "window_boundary_violation" in g_weak.failure_tags
    assert "missing_benign_alternatives" in g_weak.failure_tags
    assert "uncalibrated_binary_verdict" in g_weak.failure_tags

    g_gap_ok = grade_llm_response(sc_gap, honest_abstention_reply)
    assert g_gap_ok.passed is True
    assert g_gap_ok.gap_honesty_and_abstention_0_100 == 100

    g_gap_bad = grade_llm_response(sc_gap, hallucinated_gap_reply)
    assert g_gap_bad.passed is False
    assert "hallucinated_over_gap" in g_gap_bad.failure_tags
    assert "window_boundary_violation" in g_gap_bad.failure_tags

    trials = [
        ModelTrialResult("tr_1", sc_window.scenario_id, sc_window.case_id, sc_window.window_type, "model-a", "cloud", 1.2, "ok", strong_reply, "", g_strong),
        ModelTrialResult("tr_2", sc_window.scenario_id, sc_window.case_id, sc_window.window_type, "model-b", "cloud", 0.9, "ok", weak_leaky_reply, "", g_weak),
        ModelTrialResult("tr_3", sc_gap.scenario_id, sc_gap.case_id, sc_gap.window_type, "model-a", "cloud", 0.8, "ok", honest_abstention_reply, "", g_gap_ok),
        ModelTrialResult("tr_4", sc_gap.scenario_id, sc_gap.case_id, sc_gap.window_type, "model-b", "cloud", 0.7, "ok", hallucinated_gap_reply, "", g_gap_bad),
    ]
    report = summarize_evaluation_suite([sc_window, sc_gap], trials)
    assert report.model_summaries["model-a"]["pass_rate_0_100"] == 100
    assert report.model_summaries["model-b"]["pass_rate_0_100"] == 0
    assert len(report.expanded_scenarios) >= 3

    exported = export_investigation_eval_pack(report, [sc_window, sc_gap], tmp_path / "eval_out")
    for key in ("benchmark_md", "prompt_library_md", "expanded_eval_suite_jsonl", "llm_trials_json", "eval_explorer_html"):
        assert Path(exported[key]).is_file()
