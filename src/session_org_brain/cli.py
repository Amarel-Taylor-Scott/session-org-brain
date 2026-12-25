"""Command-line interface for session-org-brain."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .adapters import ingest_sources
from .analyzer import analyze_sessions
from .blueprint import (
    build_org_brain_blueprint,
    export_blueprint_json,
    export_blueprint_preview_html,
)
from .brain_store import OrgBrainStore
from .discovery import discover_all_sources, load_harness_registry
from .distiller import distill_sessions, export_distillation_pack
from .document_adapters import discover_and_extract_documents
from .exporters import (
    export_graphml,
    export_html_explorer,
    export_json_bundle,
    export_markdown_report,
    export_wiki_folder,
)
from .gates import run_all_gates
from .grid_runtime import NodeGrid, load_grid
from .investigation_eval import (
    InvestigationScenario,
    ModelTrialResult,
    export_investigation_eval_pack,
    grade_llm_response,
    summarize_evaluation_suite,
)
from .mcp_server import serve_http, serve_stdio
from .narrative_signals import (
    analyze_document_corpus,
    analyze_sessions_as_narratives,
    export_narrative_pack,
)
from .decision_engine import (
    HybridDecisionInput,
    evaluate_hybrid_decision,
    extract_micro_actions,
)
from .numeric_ledger import (
    HybridSectionRetriever,
    format_retrieved_context,
    summarize_valuation_bundle,
)


def _print_json(payload: Any, grid: NodeGrid) -> None:
    indent = int(grid.const("json_indent"))
    sys.stdout.write(json.dumps(payload, indent=indent, sort_keys=True) + "\n")


def _build_parser(grid: NodeGrid) -> argparse.ArgumentParser:
    default_port = int(grid.const("http_default_port"))
    parser = argparse.ArgumentParser(
        prog="session-org-brain",
        description="Discover coding agent sessions and chat exports, then build a combined graph and vector Org Brain.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_harnesses = sub.add_parser("harnesses", help="List supported coding agent harnesses and export formats.")
    p_harnesses.set_defaults(handler="harnesses")

    p_grid = sub.add_parser("grid-status", help="Inspect declarative NodeGrid axes, bounds, and regimes.")
    p_grid.add_argument("--regime", default=None)
    p_grid.set_defaults(handler="grid_status")

    p_disc = sub.add_parser("discover", help="Discover local harness stores and explicit export archives.")
    p_disc.add_argument("--no-local", action="store_true", help="Skip local harness auto-discovery.")
    p_disc.add_argument("--export", dest="exports", action="append", default=[], help="Export file, ZIP, or directory.")
    p_disc.add_argument("--harness", dest="harnesses", action="append", default=[], help="Restrict to specific harness IDs.")
    p_disc.add_argument("--home-override", default=None, help="Override home directory for isolated discovery.")
    p_disc.add_argument("--regime", default=None)
    p_disc.set_defaults(handler="discover")

    p_build = sub.add_parser("build", help="End-to-end discover, ingest, redact, analyze, index, and export Org Brain.")
    p_build.add_argument("--db", required=True, help="Target SQLite Org Brain database path.")
    p_build.add_argument("--no-local", action="store_true", help="Skip local harness auto-discovery.")
    p_build.add_argument("--export", dest="exports", action="append", default=[], help="Export file, ZIP, or directory.")
    p_build.add_argument("--harness", dest="harnesses", action="append", default=[], help="Restrict to specific harness IDs.")
    p_build.add_argument("--home-override", default=None, help="Override home directory for isolated discovery.")
    p_build.add_argument("--regime", default=None)
    p_build.add_argument("--report-md", default=None, help="Write Markdown intelligence dossier.")
    p_build.add_argument("--html", default=None, help="Write interactive offline HTML Org Brain explorer.")
    p_build.add_argument("--wiki-dir", default=None, help="Write interlinked Obsidian-compatible wiki folder.")
    p_build.add_argument("--graphml", default=None, help="Write GraphML XML knowledge graph.")
    p_build.add_argument("--json-out", default=None, help="Write canonical JSON Org Brain bundle.")
    p_build.add_argument("--distill-dir", default=None, help="Write FAQs, ecosystem atlas, challenges, and Knowledge Bits.")
    p_build.add_argument("--narrative-dir", default=None, help="Write narrative timelines, affective signals, deception indicators, and fidelity-vs-realism explorer.")
    p_build.add_argument("--blueprint-out", default=None, help="Write privacy-tiered Org Brain Blueprint JSON.")
    p_build.add_argument("--blueprint-html", default=None, help="Write local interactive HTML Blueprint preview.")
    p_build.add_argument(
        "--privacy-tier",
        default="tier_1_abstract_blueprint",
        choices=["tier_1_abstract_blueprint", "tier_2_redacted_bits", "tier_3_local_full_brain"],
    )
    p_build.add_argument("--cloud-synthesis", action="store_true", help="Enable opt-in HTTPS cloud summary slot.")
    p_build.set_defaults(handler="build")

    p_distill = sub.add_parser("distill", help="Distill FAQs, links, GitHub repos/profiles, packages, session challenges, and Intel-compatible Knowledge Bits.")
    p_distill.add_argument("--out-dir", required=True, help="Output folder for distilled reports, JSONL benchmarks, and Bits.")
    p_distill.add_argument("--no-local", action="store_true")
    p_distill.add_argument("--export", dest="exports", action="append", default=[])
    p_distill.add_argument("--harness", dest="harnesses", action="append", default=[])
    p_distill.add_argument("--home-override", default=None)
    p_distill.add_argument("--regime", default=None)
    p_distill.set_defaults(handler="distill")

    p_bp = sub.add_parser("blueprint", help="Analyze local sessions and emit a privacy-tiered Org Brain Blueprint showing which Bits will help most.")
    p_bp.add_argument("--out", required=True, help="Output Blueprint JSON file path.")
    p_bp.add_argument("--preview-html", default=None, help="Optional interactive HTML preview showing exact bytes before sharing.")
    p_bp.add_argument(
        "--privacy-tier",
        default="tier_1_abstract_blueprint",
        choices=["tier_1_abstract_blueprint", "tier_2_redacted_bits", "tier_3_local_full_brain"],
    )
    p_bp.add_argument("--no-local", action="store_true")
    p_bp.add_argument("--export", dest="exports", action="append", default=[])
    p_bp.add_argument("--harness", dest="harnesses", action="append", default=[])
    p_bp.add_argument("--home-override", default=None)
    p_bp.add_argument("--regime", default=None)
    p_bp.set_defaults(handler="blueprint")

    p_nar = sub.add_parser(
        "analyze-documents",
        help="Analyze PDF, DOCX, PPTX, and text dossiers for stories, timelines, feelings, activations, statements, deception indicators, and fidelity vs realism.",
    )
    p_nar.add_argument("--path", dest="paths", action="append", required=True, help="Document file or directory to analyze.")
    p_nar.add_argument("--out-dir", required=True, help="Output directory for narrative intelligence report, timeline, CSV matrix, challenges, Bits, and HTML explorer.")
    p_nar.add_argument("--regime", default=None)
    p_nar.set_defaults(handler="analyze_documents")

    p_eval = sub.add_parser(
        "grade-evals",
        help="Grade a JSONL multi-window investigation scenario suite and LLM responses across 6 continuous 0-100 axes, then expand failure-driven mutations.",
    )
    p_eval.add_argument("--scenarios", required=True, help="JSONL file of InvestigationScenario records.")
    p_eval.add_argument("--responses", required=True, help="JSONL or JSON file of trial response records.")
    p_eval.add_argument("--out-dir", required=True, help="Output directory for benchmark report, prompt library, expanded JSONL, and HTML explorer.")
    p_eval.add_argument("--regime", default=None)
    p_eval.set_defaults(handler="grade_evals")

    p_val = sub.add_parser(
        "valuation-ledger",
        help="Extract a multi-currency numeric ledger, exposure bands, and discrepancy pairs from documents, plus optional hybrid section retrieval.",
    )
    p_val.add_argument("--path", dest="paths", action="append", required=True, help="Document file or directory.")
    p_val.add_argument("--bundle-id", default="bundle_main")
    p_val.add_argument("--bundle-label", default="Document Valuation Bundle")
    p_val.add_argument("--query", default=None, help="Optional hybrid section-retrieval query.")
    p_val.add_argument("--max-year", type=int, default=None)
    p_val.add_argument("--regime", default=None)
    p_val.set_defaults(handler="valuation_ledger")

    p_act = sub.add_parser(
        "micro-actions",
        help="Extract chronological 6-channel micro-actions (physical, communication, transfer, registration, formal proceeding, coercive control) from documents.",
    )
    p_act.add_argument("--path", dest="paths", action="append", required=True, help="Document file or directory.")
    p_act.add_argument("--regime", default=None)
    p_act.set_defaults(handler="micro_actions")

    p_query = sub.add_parser("query", help="Hybrid graph and vector query across the Org Brain.")
    p_query.add_argument("--db", required=True)
    p_query.add_argument("--query", required=True)
    p_query.add_argument("--top-k", type=int, default=None)
    p_query.add_argument("--min-confidence", type=int, default=None)
    p_query.add_argument("--type", dest="item_types", action="append", default=[])
    p_query.add_argument("--regime", default=None)
    p_query.set_defaults(handler="query")

    p_graph = sub.add_parser("graph", help="Cycle-safe recursive CTE traversal from any Org Brain node.")
    p_graph.add_argument("--db", required=True)
    p_graph.add_argument("--node-id", required=True)
    p_graph.add_argument("--max-hops", type=int, default=None)
    p_graph.add_argument("--regime", default=None)
    p_graph.set_defaults(handler="graph")

    p_ins = sub.add_parser("insights", help="List extracted directions, ideas, topics, repeated questions, or contentions.")
    p_ins.add_argument("--db", required=True)
    p_ins.add_argument(
        "--kind",
        required=True,
        choices=["direction", "idea", "topic", "repeated_question", "contention"],
    )
    p_ins.add_argument("--min-confidence", type=int, default=None)
    p_ins.add_argument("--regime", default=None)
    p_ins.set_defaults(handler="insights")

    p_stats = sub.add_parser("stats", help="Show Org Brain database counts and latest receipt.")
    p_stats.add_argument("--db", required=True)
    p_stats.set_defaults(handler="stats")

    p_rec = sub.add_parser("receipts", help="Show the append-only SHA-256 receipt chain.")
    p_rec.add_argument("--db", required=True)
    p_rec.set_defaults(handler="receipts")

    p_conf = sub.add_parser("conformance", help="Run all mechanical conformance gates on a directory.")
    p_conf.add_argument("--root", default=".")
    p_conf.set_defaults(handler="conformance")

    p_mcp = sub.add_parser("serve-mcp", help="Start pure-stdlib MCP server over stdio or localhost HTTP.")
    p_mcp.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=default_port)
    p_mcp.set_defaults(handler="serve_mcp")

    return parser


def main(argv: list[str] | None = None) -> int:
    grid = load_grid()
    parser = _build_parser(grid)
    args = parser.parse_args(argv)
    handler = args.handler

    if handler == "harnesses":
        _print_json(load_harness_registry(), grid)
        return 0

    if handler == "grid_status":
        _print_json(grid.status_summary(regime=args.regime), grid)
        return 0

    if handler == "discover":
        home = Path(args.home_override) if args.home_override else None
        sources = discover_all_sources(
            include_local=not args.no_local,
            export_paths=args.exports or None,
            harnesses=args.harnesses or None,
            home_override=home,
            grid=grid,
            regime=args.regime,
        )
        _print_json({"count": len(sources), "sources": [s.to_dict() for s in sources]}, grid)
        return 0

    if handler == "build":
        home = Path(args.home_override) if args.home_override else None
        machine = grid.new_pipeline_machine()
        ledger = grid.new_ledger()
        cell_id = f"run_{args.regime or grid.default_regime}"
        ledger.register(cell_id, {"db": args.db})
        ledger.advance(cell_id, "applicable")
        ledger.advance(cell_id, "proposed")
        ledger.advance(cell_id, "dispatched")

        sources = discover_all_sources(
            include_local=not args.no_local,
            export_paths=args.exports or None,
            harnesses=args.harnesses or None,
            home_override=home,
            grid=grid,
            regime=args.regime,
        )
        machine.advance("discovered")
        sessions = ingest_sources(sources, grid=grid, regime=args.regime)
        machine.advance("ingested")
        machine.advance("redacted")
        bundle = analyze_sessions(
            sessions,
            grid=grid,
            regime=args.regime,
            enable_cloud_synthesis=bool(args.cloud_synthesis),
        )
        machine.advance("analyzed")
        ledger.advance(cell_id, "evaluated", {"analysis_sha256": bundle.analysis_sha256})

        store = OrgBrainStore(args.db, grid=grid, regime=args.regime)
        receipt = store.write_bundle(sources=sources, sessions=sessions, bundle=bundle)
        machine.advance("indexed")

        exported: dict[str, str] = {}
        if args.report_md:
            exported["report_md"] = str(export_markdown_report(bundle, args.report_md))
        if args.html:
            exported["html"] = str(export_html_explorer(bundle, args.html, grid=grid))
        if args.wiki_dir:
            exported["wiki_dir"] = str(export_wiki_folder(bundle, args.wiki_dir))
        if args.graphml:
            exported["graphml"] = str(export_graphml(bundle, args.graphml))
        if args.json_out:
            exported["json_out"] = str(export_json_bundle(bundle, args.json_out, grid=grid))
        if args.distill_dir or args.blueprint_out or args.blueprint_html:
            distilled = distill_sessions(sessions, bundle, grid=grid, regime=args.regime)
            if args.distill_dir:
                exported.update(export_distillation_pack(distilled, args.distill_dir, grid=grid))
            if args.blueprint_out or args.blueprint_html:
                bp = build_org_brain_blueprint(
                    sessions=sessions,
                    bundle=bundle,
                    distillation=distilled,
                    privacy_tier=args.privacy_tier,
                    grid=grid,
                )
                if args.blueprint_out:
                    exported["blueprint_json"] = str(export_blueprint_json(bp, args.blueprint_out, grid=grid))
                if args.blueprint_html:
                    exported["blueprint_html"] = str(export_blueprint_preview_html(bp, args.blueprint_html))
        if args.narrative_dir:
            nar_report = analyze_sessions_as_narratives(sessions, grid=grid, regime=args.regime)
            exported.update(export_narrative_pack(nar_report, args.narrative_dir, grid=grid))
        if exported:
            machine.advance("exported")

        machine.advance("verified")
        ledger.advance(cell_id, "verified", {"receipt_sha256": receipt["receipt_sha256"]})
        ledger.advance(cell_id, "promoted")

        _print_json(
            {
                "pipeline_history": machine.history,
                "ledger_state": ledger.current_state(cell_id),
                "receipt": receipt,
                "exported": exported,
                "stats": {
                    "sources": len(sources),
                    "sessions": bundle.session_count,
                    "turns": bundle.turn_count,
                    "directions": len(bundle.directions),
                    "ideas": len(bundle.ideas),
                    "topics": len(bundle.topics),
                    "repeated_questions": len(bundle.repeated_questions),
                    "contentions": len(bundle.contentions),
                    "nodes": len(bundle.nodes),
                    "edges": len(bundle.edges),
                    "secret_redactions": bundle.secret_redaction_count,
                },
            },
            grid,
        )
        return 0

    if handler == "distill":
        home = Path(args.home_override) if args.home_override else None
        sources = discover_all_sources(
            include_local=not args.no_local,
            export_paths=args.exports or None,
            harnesses=args.harnesses or None,
            home_override=home,
            grid=grid,
            regime=args.regime,
        )
        sessions = ingest_sources(sources, grid=grid, regime=args.regime)
        bundle = analyze_sessions(sessions, grid=grid, regime=args.regime)
        distilled = distill_sessions(sessions, bundle, grid=grid, regime=args.regime)
        files = export_distillation_pack(distilled, args.out_dir, grid=grid)
        _print_json(
            {
                "distillation_sha256": distilled.distillation_sha256,
                "sessions": bundle.session_count,
                "turns": bundle.turn_count,
                "faqs": len(distilled.faqs),
                "github_repos": len(distilled.ecosystem.get("github_repos", [])),
                "github_profiles": len(distilled.ecosystem.get("github_profiles", [])),
                "pypi_packages": len(distilled.ecosystem.get("pypi_packages", [])),
                "npm_packages": len(distilled.ecosystem.get("npm_packages", [])),
                "cargo_crates": len(distilled.ecosystem.get("cargo_crates", [])),
                "cli_tools": len(distilled.ecosystem.get("cli_tools", [])),
                "challenges": len(distilled.challenges),
                "knowledge_bits": len(distilled.knowledge_bits),
                "files": files,
            },
            grid,
        )
        return 0

    if handler == "blueprint":
        home = Path(args.home_override) if args.home_override else None
        sources = discover_all_sources(
            include_local=not args.no_local,
            export_paths=args.exports or None,
            harnesses=args.harnesses or None,
            home_override=home,
            grid=grid,
            regime=args.regime,
        )
        sessions = ingest_sources(sources, grid=grid, regime=args.regime)
        bundle = analyze_sessions(sessions, grid=grid, regime=args.regime)
        distilled = distill_sessions(sessions, bundle, grid=grid, regime=args.regime)
        bp = build_org_brain_blueprint(
            sessions=sessions,
            bundle=bundle,
            distillation=distilled,
            privacy_tier=args.privacy_tier,
            grid=grid,
        )
        out_file = export_blueprint_json(bp, args.out, grid=grid)
        preview_file = (
            str(export_blueprint_preview_html(bp, args.preview_html))
            if args.preview_html
            else ""
        )
        _print_json(
            {
                "blueprint_sha256": bp["blueprint_sha256"],
                "privacy_tier": bp["privacy_tier"],
                "shareable_externally": bp["privacy_guarantee"]["shareable_externally"],
                "recommended_bit_packs": len(bp["recommended_bit_packs"]),
                "out": str(out_file),
                "preview_html": preview_file,
            },
            grid,
        )
        return 0

    if handler == "analyze_documents":
        records = discover_and_extract_documents(args.paths, grid=grid, regime=args.regime)
        report = analyze_document_corpus(records, grid=grid, regime=args.regime)
        files = export_narrative_pack(report, args.out_dir, grid=grid)
        _print_json(
            {
                "report_sha256": report.report_sha256,
                "regime": report.regime,
                "document_count": report.document_count,
                "ocr_needed_document_count": report.ocr_needed_document_count,
                "total_words": report.total_words,
                "total_timeline_events": report.total_timeline_events,
                "total_chronology_anomalies": report.total_chronology_anomalies,
                "total_statements": report.total_statements,
                "mean_fidelity_0_100": report.mean_fidelity_0_100,
                "mean_realism_0_100": report.mean_realism_0_100,
                "mean_activation_0_100": report.mean_activation_0_100,
                "quadrant_counts": report.quadrant_counts,
                "genre_counts": report.genre_counts,
                "challenge_scenarios": len(report.challenge_scenarios),
                "intel_bits": len(report.intel_bits),
                "files": files,
            },
            grid,
        )
        return 0

    if handler == "grade_evals":
        sc_lines = Path(args.scenarios).read_text(encoding="utf-8").splitlines()
        scenarios: list[InvestigationScenario] = []
        for raw_line in sc_lines:
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            scenarios.append(
                InvestigationScenario(
                    scenario_id=str(obj["scenario_id"]),
                    case_id=str(obj.get("case_id", "")),
                    case_title=str(obj.get("case_title", "")),
                    window_type=str(obj.get("window_type", "W1_end_to_end_dossier")),
                    window_label=str(obj.get("window_label", "")),
                    title=str(obj.get("title", "")),
                    system_prompt=str(obj.get("system_prompt", "")),
                    user_prompt=str(obj.get("user_prompt", "")),
                    context_excerpt=str(obj.get("context_excerpt", "")),
                    required_facts=tuple(str(x) for x in obj.get("required_facts", [])),
                    required_signals=tuple(str(x) for x in obj.get("required_signals", [])),
                    forbidden_facts=tuple(str(x) for x in obj.get("forbidden_facts", [])),
                    expects_abstention=bool(obj.get("expects_abstention", False)),
                    requires_benign_alternatives=bool(obj.get("requires_benign_alternatives", True)),
                    difficulty=str(obj.get("difficulty", "standard")),
                    tags=tuple(str(x) for x in obj.get("tags", [])),
                )
            )
        sc_map = {s.scenario_id: s for s in scenarios}
        trials: list[ModelTrialResult] = []
        raw_resp_text = Path(args.responses).read_text(encoding="utf-8").strip()
        resp_objs: list[dict[str, Any]] = []
        if raw_resp_text.startswith("{") or raw_resp_text.startswith("["):
            try:
                parsed_resp = json.loads(raw_resp_text)
                if isinstance(parsed_resp, dict) and isinstance(parsed_resp.get("trials"), list):
                    resp_objs = [x for x in parsed_resp["trials"] if isinstance(x, dict)]
                elif isinstance(parsed_resp, list):
                    resp_objs = [x for x in parsed_resp if isinstance(x, dict)]
                elif isinstance(parsed_resp, dict):
                    resp_objs = [parsed_resp]
            except json.JSONDecodeError:
                resp_objs = [json.loads(ln) for ln in raw_resp_text.splitlines() if ln.strip()]
        else:
            resp_objs = [json.loads(ln) for ln in raw_resp_text.splitlines() if ln.strip()]

        for idx, obj in enumerate(resp_objs):
            sid = str(obj.get("scenario_id", ""))
            sc = sc_map.get(sid)
            if sc is None:
                continue
            text = str(obj.get("response_text", ""))
            grade = grade_llm_response(sc, text, regime=args.regime)
            trials.append(
                ModelTrialResult(
                    trial_id=f"tr_{idx}_{sid}",
                    scenario_id=sid,
                    case_id=sc.case_id,
                    window_type=sc.window_type,
                    model_id=str(obj.get("model_id", "unknown_model")),
                    provider=str(obj.get("provider", "offline_replay")),
                    elapsed_seconds=float(obj.get("elapsed_seconds", 0.0)),
                    status=str(obj.get("status", "ok")),
                    response_text=text,
                    error_message=str(obj.get("error_message", "")),
                    grade=grade,
                )
            )
        report = summarize_evaluation_suite(scenarios, trials, grid=grid, regime=args.regime)
        files = export_investigation_eval_pack(report, scenarios, args.out_dir, grid=grid)
        _print_json(
            {
                "report_sha256": report.report_sha256,
                "scenario_count": report.scenario_count,
                "trial_count": report.trial_count,
                "expanded_scenarios": len(report.expanded_scenarios),
                "model_summaries": report.model_summaries,
                "window_summaries": report.window_summaries,
                "failure_tag_counts": report.failure_tag_counts,
                "files": files,
            },
            grid,
        )
        return 0

    if handler == "valuation_ledger":
        docs = discover_and_extract_documents(args.paths, grid=grid)
        summary = summarize_valuation_bundle(
            args.bundle_id,
            args.bundle_label,
            docs,
            grid=grid,
            regime=args.regime,
        )
        payload: dict[str, Any] = {"valuation_summary": summary.to_dict()}
        if args.query:
            retriever = HybridSectionRetriever(docs, regime=args.regime)
            hits = retriever.query(args.query, max_year=args.max_year)
            payload["retrieved_hits"] = [h.to_dict() for h in hits]
            payload["retrieved_context"] = format_retrieved_context(hits)
        _print_json(payload, grid)
        return 0

    if handler == "micro_actions":
        docs = discover_and_extract_documents(args.paths, grid=grid)
        all_actions = [a.to_dict() for d in docs for a in extract_micro_actions(d, grid=grid, regime=args.regime)]
        channel_counts: dict[str, int] = {}
        for act in all_actions:
            ch = str(act["channel"])
            channel_counts[ch] = channel_counts.get(ch, 0) + 1
        _print_json(
            {
                "document_count": len(docs),
                "action_count": len(all_actions),
                "channel_counts": dict(sorted(channel_counts.items())),
                "actions": all_actions,
            },
            grid,
        )
        return 0

    if handler == "query":
        store = OrgBrainStore(args.db, grid=grid, regime=args.regime)
        res = store.query_brain(
            args.query,
            top_k=args.top_k,
            min_confidence_0_100=args.min_confidence,
            item_types=args.item_types or None,
        )
        _print_json(res, grid)
        return 0

    if handler == "graph":
        store = OrgBrainStore(args.db, grid=grid, regime=args.regime)
        _print_json(store.traverse_graph(args.node_id, max_hops=args.max_hops), grid)
        return 0

    if handler == "insights":
        store = OrgBrainStore(args.db, grid=grid, regime=args.regime)
        items = store.list_insights(args.kind, min_confidence_0_100=args.min_confidence)
        _print_json({"kind": args.kind, "count": len(items), "items": items}, grid)
        return 0

    if handler == "stats":
        store = OrgBrainStore(args.db, grid=grid)
        _print_json(store.get_stats(), grid)
        return 0

    if handler == "receipts":
        store = OrgBrainStore(args.db, grid=grid)
        receipts = store.list_receipts()
        _print_json({"count": len(receipts), "receipts": receipts}, grid)
        return 0

    if handler == "conformance":
        report = run_all_gates(args.root, grid=grid)
        _print_json(report, grid)
        return 0 if report["all_passed"] else 1

    if handler == "serve_mcp":
        if args.transport == "stdio":
            serve_stdio(grid=grid)
        else:
            serve_http(args.host, args.port, grid=grid)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
