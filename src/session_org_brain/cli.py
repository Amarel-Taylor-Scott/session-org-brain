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
from .brain_store import OrgBrainStore
from .discovery import discover_all_sources, load_harness_registry
from .exporters import (
    export_graphml,
    export_html_explorer,
    export_json_bundle,
    export_markdown_report,
    export_wiki_folder,
)
from .gates import run_all_gates
from .grid_runtime import NodeGrid, load_grid
from .mcp_server import serve_http, serve_stdio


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
    p_build.add_argument("--cloud-synthesis", action="store_true", help="Enable opt-in HTTPS cloud summary slot.")
    p_build.set_defaults(handler="build")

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
