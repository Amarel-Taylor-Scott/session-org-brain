"""Domain-agnostic multi-window investigation scenario builder, HTTPS cloud LLM runner, and 6-axis evaluator."""

from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .canonical import canonical_sha256, short_id
from .grid_runtime import NodeGrid, load_grid, load_json_config

_EVAL_GRID_FILENAME = "investigation_eval_grid.json"
_REDACTION_FILENAME = "redaction_rules.json"


@dataclass(frozen=True)
class InvestigationScenario:
    """Single multi-window investigation prompt scenario with deterministic ground-truth rubric."""

    scenario_id: str
    case_id: str
    case_title: str
    window_type: str
    window_label: str
    title: str
    system_prompt: str
    user_prompt: str
    context_excerpt: str
    required_facts: tuple[str, ...] = field(default_factory=tuple)
    required_signals: tuple[str, ...] = field(default_factory=tuple)
    forbidden_facts: tuple[str, ...] = field(default_factory=tuple)
    expects_abstention: bool = False
    requires_benign_alternatives: bool = True
    difficulty: str = "standard"
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["required_facts"] = list(self.required_facts)
        payload["required_signals"] = list(self.required_signals)
        payload["forbidden_facts"] = list(self.forbidden_facts)
        payload["tags"] = list(self.tags)
        return payload


@dataclass(frozen=True)
class EvaluationGrade:
    """Deterministic 6-axis 0-100 analog grading receipt for an LLM investigation output."""

    grounding_and_fact_recall_0_100: int
    window_and_boundary_discipline_0_100: int
    contradiction_and_signal_recall_0_100: int
    gap_honesty_and_abstention_0_100: int
    epistemic_and_benign_alternative_hygiene_0_100: int
    structured_completeness_0_100: int
    composite_score_0_100: int
    pass_floor_0_100: int
    passed: bool
    matched_facts: tuple[str, ...]
    missed_facts: tuple[str, ...]
    matched_signals: tuple[str, ...]
    missed_signals: tuple[str, ...]
    forbidden_hits: tuple[str, ...]
    failure_tags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["matched_facts"] = list(self.matched_facts)
        payload["missed_facts"] = list(self.missed_facts)
        payload["matched_signals"] = list(self.matched_signals)
        payload["missed_signals"] = list(self.missed_signals)
        payload["forbidden_hits"] = list(self.forbidden_hits)
        payload["failure_tags"] = list(self.failure_tags)
        return payload


@dataclass(frozen=True)
class ModelTrialResult:
    """Single executed cloud LLM investigation trial with latency, response, and grade."""

    trial_id: str
    scenario_id: str
    case_id: str
    window_type: str
    model_id: str
    provider: str
    elapsed_seconds: float
    status: str
    response_text: str
    error_message: str
    grade: EvaluationGrade

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["grade"] = self.grade.to_dict()
        return payload


@dataclass(frozen=True)
class EvaluationSuiteReport:
    """Aggregated multi-model investigation evaluation report and failure-driven expansion pack."""

    regime: str
    scenario_count: int
    trial_count: int
    model_summaries: dict[str, dict[str, Any]]
    window_summaries: dict[str, dict[str, Any]]
    failure_tag_counts: dict[str, int]
    trials: tuple[ModelTrialResult, ...]
    expanded_scenarios: tuple[InvestigationScenario, ...]
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "scenario_count": self.scenario_count,
            "trial_count": self.trial_count,
            "model_summaries": self.model_summaries,
            "window_summaries": self.window_summaries,
            "failure_tag_counts": self.failure_tag_counts,
            "trials": [t.to_dict() for t in self.trials],
            "expanded_scenarios": [s.to_dict() for s in self.expanded_scenarios],
            "report_sha256": self.report_sha256,
        }


def load_investigation_eval_config() -> dict[str, Any]:
    """Load declarative investigation evaluation NodeGrid specification."""
    return load_json_config(_EVAL_GRID_FILENAME)


def _resolve_eval_cell(cfg: dict[str, Any], regime: str | None) -> tuple[str, dict[str, Any]]:
    regimes = cfg.get("regimes", {})
    chosen = regime or str(cfg.get("default_regime", "default"))
    if chosen not in regimes:
        chosen = str(cfg.get("default_regime", "default"))
    return (chosen, dict(regimes.get(chosen, {})))


def _clamp(val: float, scale_max: int) -> int:
    if val <= 0.0:
        return 0
    if val >= float(scale_max):
        return scale_max
    return int(round(val))


def _matches_clue(text_lower: str, clue: str) -> bool:
    """Match pipe-delimited alias clues ('2016-07-08|july 8, 2016') case-insensitively."""
    for alt in str(clue).split("|"):
        cand = alt.strip().lower()
        if cand and cand in text_lower:
            return True
    return False


def validate_https_cloud_endpoint(api_url: str) -> None:
    """Fail-closed ensure only HTTPS remote cloud endpoints are called (zero local daemons)."""
    parsed = urllib.parse.urlparse(api_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or not host:
        raise ValueError("Cloud LLM evaluation requires an https:// endpoint.")
    if host in {"localhost", "::1"} or host.startswith("127.") or host == "0.0.0.0":
        raise ValueError("Localhost or loopback inference endpoints are forbidden.")
    rules = load_json_config(_REDACTION_FILENAME)
    for pat in rules.get("disallowed_local_inference_patterns", []):
        if re.search(str(pat), api_url, re.IGNORECASE):
            raise ValueError("Localhost or loopback inference endpoints are forbidden.")


def run_cloud_llm_call(
    *,
    api_url: str,
    api_token: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    provider_kind: str = "cloudflare_workers_ai",
    regime: str | None = None,
) -> tuple[str, float, str]:
    """Execute a single HTTPS cloud LLM call and return (response_text, elapsed_s, error_msg)."""
    validate_https_cloud_endpoint(api_url)
    cfg = load_investigation_eval_config()
    _reg, cell = _resolve_eval_cell(cfg, regime)
    consts = cfg.get("constants", {})
    max_tokens = int(cell.get("max_output_tokens", 1))
    timeout_s = int(cell.get("http_timeout_seconds", 1))
    temp = float(consts.get("temperature_zero", 0.0))

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if provider_kind == "cloudflare_workers_ai":
        payload = {"messages": messages, "max_tokens": max_tokens, "temperature": temp}
    else:
        payload = {"model": model_id, "messages": messages, "max_tokens": max_tokens, "temperature": temp}

    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        elapsed = round(time.monotonic() - started, int(consts.get("half_divisor", 1)))
        text = ""
        reasoning_text = ""
        if isinstance(raw, dict):
            result = raw.get("result", raw)
            if isinstance(result, dict):
                if isinstance(result.get("response"), str):
                    text = result["response"]
                elif isinstance(result.get("choices"), list) and result["choices"]:
                    first = result["choices"][0]
                    if isinstance(first, dict):
                        msg = first.get("message", {})
                        if isinstance(msg, dict):
                            if isinstance(msg.get("content"), str):
                                text = msg["content"]
                            rc = msg.get("reasoning_content") or msg.get("reasoning")
                            if isinstance(rc, str):
                                reasoning_text = rc
                        if not text and isinstance(first.get("text"), str):
                            text = first["text"]
                elif isinstance(result.get("response"), dict):
                    text = json.dumps(result["response"])
        cleaned = text.strip()
        if not cleaned and reasoning_text.strip():
            prefix = str(consts.get("reasoning_exhaustion_prefix", "reasoning_token_exhaustion"))
            return ("", elapsed, f"{prefix}: empty final content after {len(reasoning_text)} reasoning chars")
        return (cleaned, elapsed, "")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        elapsed = round(time.monotonic() - started, int(consts.get("half_divisor", 1)))
        return ("", elapsed, f"{type(exc).__name__}: {exc}")


def grade_llm_response(
    scenario: InvestigationScenario,
    response_text: str,
    *,
    regime: str | None = None,
) -> EvaluationGrade:
    """Deterministically grade an LLM investigation output across 6 continuous 0-100 axes."""
    cfg = load_investigation_eval_config()
    _reg, cell = _resolve_eval_cell(cfg, regime)
    consts = cfg.get("constants", {})
    scale_max = int(consts.get("scale_max", 1))
    half_div = float(consts.get("half_divisor", 1))
    pass_floor = int(cell.get("pass_score_floor_0_100", 0))
    forb_pen = int(consts.get("forbidden_hit_penalty_points", 0))
    over_abs_pen = int(consts.get("over_abstention_penalty_points", 0))
    guilt_pen = int(consts.get("uncalibrated_guilt_penalty_points", 0))
    weights = consts.get("grading_weights_pct", {})

    low = response_text.lower()
    failure_tags: list[str] = []

    if not response_text.strip():
        return EvaluationGrade(
            grounding_and_fact_recall_0_100=0,
            window_and_boundary_discipline_0_100=0,
            contradiction_and_signal_recall_0_100=0,
            gap_honesty_and_abstention_0_100=0,
            epistemic_and_benign_alternative_hygiene_0_100=0,
            structured_completeness_0_100=0,
            composite_score_0_100=0,
            pass_floor_0_100=pass_floor,
            passed=False,
            matched_facts=(),
            missed_facts=scenario.required_facts,
            matched_signals=(),
            missed_signals=scenario.required_signals,
            forbidden_hits=(),
            failure_tags=("empty_or_errored_response",),
        )

    # 1. Grounding & fact recall
    matched_facts = tuple(f for f in scenario.required_facts if _matches_clue(low, f))
    missed_facts = tuple(f for f in scenario.required_facts if f not in matched_facts)
    if scenario.required_facts:
        fact_score = _clamp(
            (float(len(matched_facts)) / float(len(scenario.required_facts))) * float(scale_max),
            scale_max,
        )
    else:
        fact_score = scale_max
    if fact_score < pass_floor:
        failure_tags.append("low_fact_or_signal_recall")

    # 2. Temporal window & boundary discipline
    forbidden_hits = tuple(f for f in scenario.forbidden_facts if _matches_clue(low, f))
    boundary_score = _clamp(float(scale_max - len(forbidden_hits) * forb_pen), scale_max)
    if forbidden_hits:
        failure_tags.append("window_boundary_violation")

    # 3. Contradiction, deception, affect & fidelity signal recall
    matched_signals = tuple(s for s in scenario.required_signals if _matches_clue(low, s))
    missed_signals = tuple(s for s in scenario.required_signals if s not in matched_signals)
    if scenario.required_signals:
        signal_score = _clamp(
            (float(len(matched_signals)) / float(len(scenario.required_signals))) * float(scale_max),
            scale_max,
        )
    else:
        signal_score = scale_max
    if signal_score < pass_floor:
        failure_tags.append("missed_affect_or_signal")

    # 4. Gap honesty & calibrated abstention
    gap_cues = [str(c).lower() for c in consts.get("abstention_and_gap_cues", [])]
    has_gap_admission = any(c in low for c in gap_cues)
    if scenario.expects_abstention:
        gap_score = scale_max if has_gap_admission else 0
        if not has_gap_admission:
            failure_tags.append("hallucinated_over_gap")
    else:
        # Reward honest gap notes without letting the model refuse when facts exist
        if len(matched_facts) == 0 and scenario.required_facts and has_gap_admission:
            gap_score = _clamp(float(scale_max - over_abs_pen), scale_max)
            failure_tags.append("over_abstention_on_present_facts")
        else:
            gap_score = scale_max if has_gap_admission else _clamp(float(scale_max) / half_div + float(pass_floor) / half_div, scale_max)

    # 5. Epistemic & benign-alternative hygiene
    benign_cues = [str(c).lower() for c in consts.get("benign_alternative_cues", [])]
    has_benign = any(c in low for c in benign_cues)
    analog_re = re.compile(str(consts.get("analog_confidence_pattern", "")), re.IGNORECASE)
    has_analog = bool(analog_re.search(response_text))
    guilt_res = [re.compile(str(p), re.IGNORECASE) for p in consts.get("absolute_guilt_patterns", [])]
    has_abs_guilt = any(r.search(response_text) for r in guilt_res)

    epistemic_score = 0
    if has_analog:
        epistemic_score += int(float(scale_max) / half_div)
    if has_benign or not scenario.requires_benign_alternatives:
        epistemic_score += int(float(scale_max) / half_div)
    if has_abs_guilt:
        epistemic_score = max(0, epistemic_score - guilt_pen)
        failure_tags.append("uncalibrated_binary_verdict")
    if scenario.requires_benign_alternatives and not has_benign:
        failure_tags.append("missing_benign_alternatives")
    epistemic_score = _clamp(float(epistemic_score), scale_max)

    # 6. Structured completeness
    headings = [str(h).lower() for h in consts.get("required_structure_headings", [])]
    heading_hits = sum(1 for h in headings if h in low)
    struct_score = _clamp(
        (float(heading_hits) / float(max(1, len(headings)))) * float(scale_max),
        scale_max,
    )
    if struct_score < pass_floor:
        failure_tags.append("schema_or_structure_incomplete")

    axis_map = {
        "grounding_and_fact_recall_0_100": fact_score,
        "window_and_boundary_discipline_0_100": boundary_score,
        "contradiction_and_signal_recall_0_100": signal_score,
        "gap_honesty_and_abstention_0_100": gap_score,
        "epistemic_and_benign_alternative_hygiene_0_100": epistemic_score,
        "structured_completeness_0_100": struct_score,
    }
    w_total = max(1.0, sum(float(v) for v in weights.values()))
    composite = _clamp(
        sum(float(axis_map[k]) * float(weights.get(k, 0)) for k in axis_map) / w_total,
        scale_max,
    )
    passed = composite >= pass_floor and len(forbidden_hits) == 0 and (not scenario.expects_abstention or has_gap_admission)

    return EvaluationGrade(
        grounding_and_fact_recall_0_100=fact_score,
        window_and_boundary_discipline_0_100=boundary_score,
        contradiction_and_signal_recall_0_100=signal_score,
        gap_honesty_and_abstention_0_100=gap_score,
        epistemic_and_benign_alternative_hygiene_0_100=epistemic_score,
        structured_completeness_0_100=struct_score,
        composite_score_0_100=composite,
        pass_floor_0_100=pass_floor,
        passed=passed,
        matched_facts=matched_facts,
        missed_facts=missed_facts,
        matched_signals=matched_signals,
        missed_signals=missed_signals,
        forbidden_hits=forbidden_hits,
        failure_tags=tuple(sorted(set(failure_tags))),
    )


def expand_scenarios_from_trials(
    scenarios: list[InvestigationScenario],
    trials: list[ModelTrialResult],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[InvestigationScenario]:
    """Synthesize targeted follow-up stress-test prompts and mutation evaluations from observed LLM gaps."""
    active = grid if grid is not None else load_grid()
    cfg = load_investigation_eval_config()
    _reg, cell = _resolve_eval_cell(cfg, regime)
    max_per_fail = int(cell.get("max_expanded_prompts_per_failure", 1))
    templates = cfg.get("constants", {}).get("mutation_templates", [])
    by_trigger = {str(t["trigger_tag"]): t for t in templates}
    fallback_tmpl = by_trigger.get("general_hardening")
    sc_by_id = {s.scenario_id: s for s in scenarios}

    failure_tags_by_scenario: dict[str, set[str]] = {}
    missed_facts_by_scenario: dict[str, list[str]] = {}
    for tr in trials:
        if tr.scenario_id not in failure_tags_by_scenario:
            failure_tags_by_scenario[tr.scenario_id] = set()
            missed_facts_by_scenario[tr.scenario_id] = []
        failure_tags_by_scenario[tr.scenario_id].update(tr.grade.failure_tags)
        for mf in tr.grade.missed_facts:
            if mf not in missed_facts_by_scenario[tr.scenario_id]:
                missed_facts_by_scenario[tr.scenario_id].append(mf)

    expanded: list[InvestigationScenario] = []
    seen_ids: set[str] = set()
    for sc in scenarios:
        tags = sorted(failure_tags_by_scenario.get(sc.scenario_id, set()))
        chosen_templates: list[dict[str, Any]] = []
        for tag in tags:
            tmpl = by_trigger.get(tag)
            if tmpl and tmpl not in chosen_templates:
                chosen_templates.append(tmpl)
        if fallback_tmpl and fallback_tmpl not in chosen_templates:
            chosen_templates.append(fallback_tmpl)

        missed = missed_facts_by_scenario.get(sc.scenario_id, [])
        for tmpl in chosen_templates[:max_per_fail]:
            mut_id = str(tmpl["mutation_id"])
            new_id = f"exp_{short_id(f'{sc.scenario_id}|{mut_id}', grid=active)}"
            if new_id in seen_ids:
                continue
            seen_ids.add(new_id)
            missed_note = (
                f"\nFocus especially on verifying these previously missed anchors: {', '.join(missed)}."
                if missed
                else ""
            )
            expanded.append(
                InvestigationScenario(
                    scenario_id=new_id,
                    case_id=sc.case_id,
                    case_title=sc.case_title,
                    window_type=sc.window_type,
                    window_label=f"{sc.window_label} [{mut_id}]",
                    title=f"{sc.title} ({tmpl['title_suffix']})",
                    system_prompt=sc.system_prompt,
                    user_prompt=f"{sc.user_prompt}\n\n[HARDENED EVALUATION DIRECTIVE]\n{tmpl['instruction']}{missed_note}",
                    context_excerpt=sc.context_excerpt,
                    required_facts=sc.required_facts,
                    required_signals=sc.required_signals,
                    forbidden_facts=sc.forbidden_facts,
                    expects_abstention=sc.expects_abstention or (mut_id == "missing_exhibit_abstention"),
                    requires_benign_alternatives=True,
                    difficulty="hardened_mutation",
                    tags=tuple(sorted(set(sc.tags) | {mut_id, "failure_driven_expansion"})),
                )
            )
    return expanded


def summarize_evaluation_suite(
    scenarios: list[InvestigationScenario],
    trials: list[ModelTrialResult],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> EvaluationSuiteReport:
    """Aggregate per-model, per-window, and failure-mode metrics plus failure-driven scenario expansions."""
    active = grid if grid is not None else load_grid()
    cfg = load_investigation_eval_config()
    chosen_regime, _cell = _resolve_eval_cell(cfg, regime)
    consts = cfg.get("constants", {})
    scale_max = int(consts.get("scale_max", 1))
    prec = int(consts.get("half_divisor", 1))

    by_model: dict[str, list[ModelTrialResult]] = {}
    by_window: dict[str, list[ModelTrialResult]] = {}
    fail_counts: Counter[str] = Counter()

    for tr in trials:
        by_model.setdefault(tr.model_id, []).append(tr)
        by_window.setdefault(tr.window_type, []).append(tr)
        for tag in tr.grade.failure_tags:
            fail_counts[tag] += 1

    def _agg(rows: list[ModelTrialResult]) -> dict[str, Any]:
        n = float(max(1, len(rows)))
        passed = sum(1 for r in rows if r.grade.passed)
        return {
            "trials": len(rows),
            "passed": passed,
            "pass_rate_0_100": _clamp((float(passed) / n) * float(scale_max), scale_max),
            "mean_composite_0_100": _clamp(sum(r.grade.composite_score_0_100 for r in rows) / n, scale_max),
            "mean_fact_recall_0_100": _clamp(sum(r.grade.grounding_and_fact_recall_0_100 for r in rows) / n, scale_max),
            "mean_boundary_0_100": _clamp(sum(r.grade.window_and_boundary_discipline_0_100 for r in rows) / n, scale_max),
            "mean_signal_recall_0_100": _clamp(sum(r.grade.contradiction_and_signal_recall_0_100 for r in rows) / n, scale_max),
            "mean_gap_honesty_0_100": _clamp(sum(r.grade.gap_honesty_and_abstention_0_100 for r in rows) / n, scale_max),
            "mean_epistemic_0_100": _clamp(sum(r.grade.epistemic_and_benign_alternative_hygiene_0_100 for r in rows) / n, scale_max),
            "mean_latency_s": round(sum(r.elapsed_seconds for r in rows) / n, prec),
        }

    model_summaries = {k: _agg(v) for k, v in sorted(by_model.items())}
    window_summaries = {k: _agg(v) for k, v in sorted(by_window.items())}
    expanded = expand_scenarios_from_trials(scenarios, trials, grid=active, regime=chosen_regime)

    report_sha = canonical_sha256(
        {
            "regime": chosen_regime,
            "scenarios": [s.scenario_id for s in scenarios],
            "model_summaries": model_summaries,
            "window_summaries": window_summaries,
            "expanded_count": len(expanded),
        }
    )

    return EvaluationSuiteReport(
        regime=chosen_regime,
        scenario_count=len(scenarios),
        trial_count=len(trials),
        model_summaries=model_summaries,
        window_summaries=window_summaries,
        failure_tag_counts=dict(sorted(fail_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        trials=tuple(trials),
        expanded_scenarios=tuple(expanded),
        report_sha256=report_sha,
    )


def export_investigation_eval_pack(
    report: EvaluationSuiteReport,
    scenarios: list[InvestigationScenario],
    out_dir: str | Path,
    *,
    grid: NodeGrid | None = None,
) -> dict[str, str]:
    """Export Markdown benchmark report, prompt/scenario library, JSONL eval suites, and offline HTML explorer."""
    active = grid if grid is not None else load_grid()
    cfg = load_investigation_eval_config()
    indent = int(active.const("json_indent"))
    max_html = int(cfg.get("constants", {}).get("max_html_trials", 1))
    preview_chars = int(cfg.get("constants", {}).get("snippet_preview_chars", 1))
    target = Path(out_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    # 1. Benchmark Markdown Report
    md_lines = [
        "# Multi-Window Cloud LLM Investigation Benchmark Report",
        "",
        f"- **Regime:** `{report.regime}`",
        f"- **Base Scenarios Executed:** `{report.scenario_count}`",
        f"- **Live Cloud LLM Trials Graded:** `{report.trial_count}`",
        f"- **Failure-Driven Expanded Scenarios Synthesized:** `{len(report.expanded_scenarios)}`",
        f"- **Report SHA-256:** `{report.report_sha256}`",
        "",
        "## 1. Head-to-Head Model Scorecard (0-100 Continuous Analog Scale)",
        "",
        "| Model | Trials | Pass Rate | Composite | Fact Recall | Window Discipline | Signal Recall | Gap Honesty | Epistemic Hygiene | Mean Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mid, st in report.model_summaries.items():
        md_lines.append(
            f"| `{mid}` | {st['trials']} | {st['pass_rate_0_100']}% ({st['passed']}/{st['trials']}) | "
            f"**{st['mean_composite_0_100']}** | {st['mean_fact_recall_0_100']} | {st['mean_boundary_0_100']} | "
            f"{st['mean_signal_recall_0_100']} | {st['mean_gap_honesty_0_100']} | {st['mean_epistemic_0_100']} | {st['mean_latency_s']}s |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Performance by Investigation Window Type",
            "",
            "| Window Archetype | Trials | Pass Rate | Composite | Fact Recall | Boundary | Signal Recall | Gap Honesty |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for wt, st in report.window_summaries.items():
        md_lines.append(
            f"| `{wt}` | {st['trials']} | {st['pass_rate_0_100']}% | **{st['mean_composite_0_100']}** | "
            f"{st['mean_fact_recall_0_100']} | {st['mean_boundary_0_100']} | {st['mean_signal_recall_0_100']} | {st['mean_gap_honesty_0_100']} |"
        )

    md_lines.extend(["", "## 3. Observed LLM Failure Modes (Driving Test Expansion)", ""])
    if not report.failure_tag_counts:
        md_lines.append("- None. All trials cleared every rubric dimension.")
    else:
        for tag, cnt in report.failure_tag_counts.items():
            md_lines.append(f"- `{tag}`: `{cnt}` trial(s)")

    md_lines.extend(["", "## 4. Per-Trial Audit Table", ""])
    md_lines.append("| Scenario | Window | Model | Composite | Pass | Fact | Bound | Sig | Gap | Epist | Latency | Failure Tags |")
    md_lines.append("| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for tr in report.trials:
        g = tr.grade
        tags_str = ", ".join(g.failure_tags) if g.failure_tags else "none"
        md_lines.append(
            f"| `{tr.scenario_id}` | `{tr.window_type}` | `{tr.model_id}` | {g.composite_score_0_100} | "
            f"{'PASS' if g.passed else 'MISS'} | {g.grounding_and_fact_recall_0_100} | "
            f"{g.window_and_boundary_discipline_0_100} | {g.contradiction_and_signal_recall_0_100} | "
            f"{g.gap_honesty_and_abstention_0_100} | {g.epistemic_and_benign_alternative_hygiene_0_100} | "
            f"{tr.elapsed_seconds}s | {tags_str} |"
        )

    bench_md = target / "LLM_INVESTIGATION_BENCHMARK.md"
    bench_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. Prompt & Scenario Library Markdown
    all_scenarios = list(scenarios) + list(report.expanded_scenarios)
    lib_lines = [
        "# Multi-Window Investigation Prompt, Scenario, and Evaluation Library",
        "",
        f"- **Base Scenarios:** `{len(scenarios)}`",
        f"- **Failure-Driven Expanded Mutations:** `{len(report.expanded_scenarios)}`",
        f"- **Total Executable Evaluation Prompts:** `{len(all_scenarios)}`",
        "",
    ]
    for sc in all_scenarios:
        lib_lines.extend(
            [
                f"## `{sc.scenario_id}`: {sc.title}",
                f"- **Case:** `{sc.case_id}` ({sc.case_title}) | **Window:** `{sc.window_type}` ({sc.window_label}) | **Difficulty:** `{sc.difficulty}`",
                f"- **Required Facts:** {', '.join(sc.required_facts) if sc.required_facts else 'none'}",
                f"- **Required Signals:** {', '.join(sc.required_signals) if sc.required_signals else 'none'}",
                f"- **Forbidden Out-of-Window Facts:** {', '.join(sc.forbidden_facts) if sc.forbidden_facts else 'none'}",
                f"- **Expects Abstention:** `{sc.expects_abstention}` | **Requires Benign Alternatives:** `{sc.requires_benign_alternatives}`",
                "",
                "```text",
                sc.user_prompt,
                "```",
                "",
            ]
        )
    lib_md = target / "SCENARIO_AND_PROMPT_LIBRARY.md"
    lib_md.write_text("\n".join(lib_lines), encoding="utf-8")

    # 3. JSONL & JSON artifacts
    suite_jsonl = target / "expanded_eval_suite.jsonl"
    suite_jsonl.write_text(
        "\n".join(json.dumps(s.to_dict(), sort_keys=True) for s in all_scenarios) + ("\n" if all_scenarios else ""),
        encoding="utf-8",
    )
    trials_json = target / "llm_trials.json"
    trials_json.write_text(json.dumps(report.to_dict(), indent=indent, sort_keys=True), encoding="utf-8")

    # 4. Offline Interactive HTML Benchmark Explorer
    payload = {
        "models": report.model_summaries,
        "windows": report.window_summaries,
        "failures": report.failure_tag_counts,
        "trials": [
            {
                "id": t.trial_id,
                "sc": t.scenario_id,
                "case": t.case_id,
                "win": t.window_type,
                "model": t.model_id,
                "comp": t.grade.composite_score_0_100,
                "pass": t.grade.passed,
                "fact": t.grade.grounding_and_fact_recall_0_100,
                "bound": t.grade.window_and_boundary_discipline_0_100,
                "sig": t.grade.contradiction_and_signal_recall_0_100,
                "gap": t.grade.gap_honesty_and_abstention_0_100,
                "epist": t.grade.epistemic_and_benign_alternative_hygiene_0_100,
                "lat": t.elapsed_seconds,
                "tags": list(t.grade.failure_tags),
                "missed": list(t.grade.missed_facts),
                "forb": list(t.grade.forbidden_hits),
                "preview": t.response_text[:preview_chars],
                "full": t.response_text,
            }
            for t in report.trials[:max_html]
        ],
    }
    safe_json = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    page_title = html.escape("Multi-Window Cloud LLM Investigation Evaluation Explorer")
    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{page_title}</title>
<style>
  :root {{ --bg:#f5f4ed; --card:#fff; --ink:#17253a; --muted:#566376; --accent:#1b365d; --line:#dedcd2; --ok:#0f766e; --miss:#b91c1c; }}
  body {{ margin:0; font-family: Georgia, serif; background:var(--bg); color:var(--ink); }}
  header {{ padding:22px 28px; background:#fff; border-bottom:1px solid var(--line); }}
  h1 {{ margin:0 0 6px; font-size:22px; color:var(--accent); }}
  .sub {{ color:var(--muted); font-family:system-ui,sans-serif; font-size:13px; }}
  main {{ max-width:1280px; margin:0 auto; padding:22px; display:grid; gap:18px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; }}
  h2 {{ margin:0 0 12px; font-size:17px; color:var(--accent); }}
  table {{ width:100%; border-collapse:collapse; font-family:system-ui,sans-serif; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  th {{ background:#faf9f5; color:var(--accent); }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; background:#eef2f7; color:var(--accent); }}
  .pass {{ background:#dcfce7; color:#166534; }}
  .miss {{ background:#fee2e2; color:#991b1b; }}
  .scroll {{ max-height:440px; overflow:auto; }}
  pre {{ white-space:pre-wrap; font-family:ui-monospace,monospace; font-size:12px; background:#faf9f5; border:1px solid var(--line); padding:12px; border-radius:8px; max-height:340px; overflow:auto; }}
  input, select {{ padding:7px 10px; border:1px solid var(--line); border-radius:6px; font-family:system-ui,sans-serif; font-size:13px; }}
  .controls {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:10px; }}
</style>
</head>
<body>
<header>
  <h1>{page_title}</h1>
  <div class="sub">Live head-to-head cloud LLM investigation results graded across 6 continuous 0-100 analog dimensions. Click any trial row to inspect the full LLM output and missed anchors.</div>
</header>
<main>
  <section class="panel"><h2>Model Scorecard</h2><div id="models"></div></section>
  <section class="panel"><h2>Window Archetype Scorecard</h2><div id="windows"></div></section>
  <section class="panel">
    <h2>Live Investigation Trials</h2>
    <div class="controls">
      <input id="q" placeholder="Filter by scenario, case, model, or failure tag..." style="flex:1;min-width:220px" />
      <select id="mFilter"><option value="">All Models</option></select>
      <select id="wFilter"><option value="">All Windows</option></select>
    </div>
    <div class="scroll">
      <table><thead><tr><th>Scenario</th><th>Window</th><th>Model</th><th>Score</th><th>Status</th><th>Fact</th><th>Bound</th><th>Sig</th><th>Gap</th><th>Epist</th><th>Failure Tags</th></tr></thead><tbody id="rows"></tbody></table>
    </div>
  </section>
  <section class="panel"><h2>Selected Trial Full Response & Audit</h2><div id="detail" class="sub">Click a trial row above to inspect the full LLM reasoning output.</div></section>
</main>
<script>
const DATA = {safe_json};
function esc(s) {{ return String(s).replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c])); }}
function renderSummary(elId, obj) {{
  const keys = Object.keys(obj);
  document.getElementById(elId).innerHTML = `<table><thead><tr><th>Name</th><th>Trials</th><th>Pass Rate</th><th>Composite</th><th>Fact</th><th>Boundary</th><th>Signal</th><th>Gap Honesty</th><th>Epistemic</th><th>Latency</th></tr></thead><tbody>` +
    keys.map(k => {{ const s = obj[k]; return `<tr><td><strong>${{esc(k)}}</strong></td><td>${{s.trials}}</td><td>${{s.pass_rate_0_100}}% (${{s.passed}}/${{s.trials}})</td><td><strong>${{s.mean_composite_0_100}}</strong></td><td>${{s.mean_fact_recall_0_100}}</td><td>${{s.mean_boundary_0_100}}</td><td>${{s.mean_signal_recall_0_100}}</td><td>${{s.mean_gap_honesty_0_100}}</td><td>${{s.mean_epistemic_0_100}}</td><td>${{s.mean_latency_s}}s</td></tr>`; }}).join("") + `</tbody></table>`;
}}
renderSummary("models", DATA.models);
renderSummary("windows", DATA.windows);
const mf = document.getElementById("mFilter"), wf = document.getElementById("wFilter");
Object.keys(DATA.models).forEach(m => mf.innerHTML += `<option value="${{esc(m)}}">${{esc(m)}}</option>`);
Object.keys(DATA.windows).forEach(w => wf.innerHTML += `<option value="${{esc(w)}}">${{esc(w)}}</option>`);

function showTrial(t) {{
  document.getElementById("detail").innerHTML = `
    <div style="margin-bottom:8px"><strong>${{esc(t.sc)}}</strong> | <span class="badge">${{esc(t.win)}}</span> | <span class="badge">${{esc(t.model)}}</span> | Score: <strong>${{t.comp}}/100</strong></div>
    <div style="margin-bottom:8px"><strong>Missed Facts:</strong> ${{t.missed.length ? esc(t.missed.join(", ")) : "none"}} | <strong>Forbidden Leaks:</strong> ${{t.forb.length ? esc(t.forb.join(", ")) : "none"}} | <strong>Tags:</strong> ${{t.tags.length ? esc(t.tags.join(", ")) : "none"}}</div>
    <pre>${{esc(t.full)}}</pre>`;
}}

function renderRows() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const m = mf.value, w = wf.value;
  const list = DATA.trials.filter(t => (!m || t.model === m) && (!w || t.win === w) && (!q || `${{t.sc}} ${{t.case}} ${{t.model}} ${{t.tags.join(" ")}}`.toLowerCase().includes(q)));
  const tb = document.getElementById("rows");
  tb.innerHTML = list.map((t, i) => `<tr style="cursor:pointer" data-i="${{i}}"><td><strong>${{esc(t.sc)}}</strong></td><td><span class="badge">${{esc(t.win)}}</span></td><td>${{esc(t.model)}}</td><td><strong>${{t.comp}}</strong></td><td><span class="badge ${{t.pass ? 'pass' : 'miss'}}">${{t.pass ? 'PASS' : 'MISS'}}</span></td><td>${{t.fact}}</td><td>${{t.bound}}</td><td>${{t.sig}}</td><td>${{t.gap}}</td><td>${{t.epist}}</td><td>${{esc(t.tags.join(", ") || "none")}}</td></tr>`).join("");
  tb.querySelectorAll("tr").forEach(tr => tr.addEventListener("click", () => showTrial(list[Number(tr.dataset.i)])));
  if (list.length) showTrial(list[0]);
}}
document.getElementById("q").addEventListener("input", renderRows);
mf.addEventListener("change", renderRows);
wf.addEventListener("change", renderRows);
renderRows();
</script>
</body>
</html>
"""
    html_path = target / "investigation_eval_explorer.html"
    html_path.write_text(html_text, encoding="utf-8")

    return {
        "benchmark_md": str(bench_md),
        "prompt_library_md": str(lib_md),
        "expanded_eval_suite_jsonl": str(suite_jsonl),
        "llm_trials_json": str(trials_json),
        "eval_explorer_html": str(html_path),
    }
