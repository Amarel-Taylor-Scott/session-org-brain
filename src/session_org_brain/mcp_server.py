"""Pure-stdlib MCP server (stdio and localhost HTTP) exposing Session Org Brain tools."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from . import __version__
from .adapters import ingest_sources
from .analyzer import analyze_sessions
from .blueprint import build_org_brain_blueprint
from .brain_store import OrgBrainStore
from .discovery import discover_all_sources
from .distiller import distill_sessions
from .grid_runtime import NodeGrid, load_grid

_PROTOCOL_VERSION = "2024-11-05"
_SERVER_NAME = "session-org-brain"


def tool_definitions() -> list[dict[str, Any]]:
    """Return MCP tool schemas exposed by session-org-brain."""
    return [
        {
            "name": "session_brain_discover",
            "description": "Discover local coding agent session stores and optional export paths.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_local": {"type": "boolean", "default": True},
                    "export_paths": {"type": "array", "items": {"type": "string"}},
                    "harnesses": {"type": "array", "items": {"type": "string"}},
                    "regime": {"type": "string"},
                },
            },
        },
        {
            "name": "session_brain_build",
            "description": "Ingest sessions, redact secrets, analyze topics/directions/ideas/questions/contentions, and update the SQLite Org Brain.",
            "inputSchema": {
                "type": "object",
                "required": ["db_path"],
                "properties": {
                    "db_path": {"type": "string"},
                    "include_local": {"type": "boolean", "default": True},
                    "export_paths": {"type": "array", "items": {"type": "string"}},
                    "harnesses": {"type": "array", "items": {"type": "string"}},
                    "regime": {"type": "string"},
                },
            },
        },
        {
            "name": "session_brain_query",
            "description": "Hybrid graph and vector query across the Org Brain with continuous 0-100 analog confidence.",
            "inputSchema": {
                "type": "object",
                "required": ["db_path", "query"],
                "properties": {
                    "db_path": {"type": "string"},
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "min_confidence_0_100": {"type": "integer"},
                    "item_types": {"type": "array", "items": {"type": "string"}},
                    "regime": {"type": "string"},
                },
            },
        },
        {
            "name": "session_brain_traverse",
            "description": "Cycle-safe recursive CTE graph traversal from any Org Brain node.",
            "inputSchema": {
                "type": "object",
                "required": ["db_path", "start_node_id"],
                "properties": {
                    "db_path": {"type": "string"},
                    "start_node_id": {"type": "string"},
                    "max_hops": {"type": "integer"},
                    "regime": {"type": "string"},
                },
            },
        },
        {
            "name": "session_brain_insights",
            "description": "List stored directions, ideas, topics, repeated_question clusters, or contentions above a 0-100 confidence floor.",
            "inputSchema": {
                "type": "object",
                "required": ["db_path", "kind"],
                "properties": {
                    "db_path": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["direction", "idea", "topic", "repeated_question", "contention"],
                    },
                    "min_confidence_0_100": {"type": "integer"},
                    "regime": {"type": "string"},
                },
            },
        },
        {
            "name": "session_brain_stats",
            "description": "Return counts across all Org Brain tables and the latest SHA-256 receipt.",
            "inputSchema": {
                "type": "object",
                "required": ["db_path"],
                "properties": {"db_path": {"type": "string"}},
            },
        },
        {
            "name": "session_brain_receipts",
            "description": "List the append-only SHA-256 receipt chain recorded in the Org Brain.",
            "inputSchema": {
                "type": "object",
                "required": ["db_path"],
                "properties": {"db_path": {"type": "string"}},
            },
        },
        {
            "name": "session_brain_grid_status",
            "description": "Inspect the active NodeGrid axes, bounds, regimes, and declared pipeline states.",
            "inputSchema": {
                "type": "object",
                "properties": {"regime": {"type": "string"}},
            },
        },
        {
            "name": "session_brain_distill",
            "description": "Distill FAQs, GitHub repos/profiles, PyPI/npm/Cargo packages, CLI tools, session challenges, and Intel-compatible Knowledge Bits.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_local": {"type": "boolean", "default": True},
                    "export_paths": {"type": "array", "items": {"type": "string"}},
                    "harnesses": {"type": "array", "items": {"type": "string"}},
                    "regime": {"type": "string"},
                },
            },
        },
        {
            "name": "session_brain_blueprint",
            "description": "Generate a privacy-tiered Org Brain Blueprint recommending high-impact Bit packs without leaking raw transcripts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_local": {"type": "boolean", "default": True},
                    "export_paths": {"type": "array", "items": {"type": "string"}},
                    "harnesses": {"type": "array", "items": {"type": "string"}},
                    "privacy_tier": {
                        "type": "string",
                        "enum": [
                            "tier_1_abstract_blueprint",
                            "tier_2_redacted_bits",
                            "tier_3_local_full_brain",
                        ],
                    },
                    "regime": {"type": "string"},
                },
            },
        },
    ]


def dispatch_tool(name: str, arguments: dict[str, Any], *, grid: NodeGrid | None = None) -> dict[str, Any]:
    """Execute one MCP tool call deterministically."""
    active = grid if grid is not None else load_grid()
    regime = arguments.get("regime")

    if name == "session_brain_discover":
        sources = discover_all_sources(
            include_local=bool(arguments.get("include_local", True)),
            export_paths=arguments.get("export_paths"),
            harnesses=arguments.get("harnesses"),
            grid=active,
            regime=regime,
        )
        return {"count": len(sources), "sources": [s.to_dict() for s in sources]}

    if name == "session_brain_build":
        db_path = str(arguments["db_path"])
        machine = active.new_pipeline_machine()
        sources = discover_all_sources(
            include_local=bool(arguments.get("include_local", True)),
            export_paths=arguments.get("export_paths"),
            harnesses=arguments.get("harnesses"),
            grid=active,
            regime=regime,
        )
        machine.advance("discovered")
        sessions = ingest_sources(sources, grid=active, regime=regime)
        machine.advance("ingested")
        machine.advance("redacted")
        bundle = analyze_sessions(sessions, grid=active, regime=regime)
        machine.advance("analyzed")
        store = OrgBrainStore(db_path, grid=active, regime=regime)
        receipt = store.write_bundle(sources=sources, sessions=sessions, bundle=bundle)
        machine.advance("indexed")
        machine.advance("verified")
        return {
            "pipeline_history": machine.history,
            "receipt": receipt,
            "analysis": bundle.to_dict(),
        }

    if name == "session_brain_query":
        store = OrgBrainStore(str(arguments["db_path"]), grid=active, regime=regime)
        return store.query_brain(
            str(arguments["query"]),
            top_k=arguments.get("top_k"),
            min_confidence_0_100=arguments.get("min_confidence_0_100"),
            item_types=arguments.get("item_types"),
        )

    if name == "session_brain_traverse":
        store = OrgBrainStore(str(arguments["db_path"]), grid=active, regime=regime)
        return store.traverse_graph(
            str(arguments["start_node_id"]),
            max_hops=arguments.get("max_hops"),
        )

    if name == "session_brain_insights":
        store = OrgBrainStore(str(arguments["db_path"]), grid=active, regime=regime)
        items = store.list_insights(
            str(arguments["kind"]),
            min_confidence_0_100=arguments.get("min_confidence_0_100"),
        )
        return {"kind": str(arguments["kind"]), "count": len(items), "items": items}

    if name == "session_brain_stats":
        store = OrgBrainStore(str(arguments["db_path"]), grid=active, regime=regime)
        return store.get_stats()

    if name == "session_brain_receipts":
        store = OrgBrainStore(str(arguments["db_path"]), grid=active, regime=regime)
        receipts = store.list_receipts()
        return {"count": len(receipts), "receipts": receipts}

    if name == "session_brain_grid_status":
        return active.status_summary(regime=regime)

    if name == "session_brain_distill":
        sources = discover_all_sources(
            include_local=bool(arguments.get("include_local", True)),
            export_paths=arguments.get("export_paths"),
            harnesses=arguments.get("harnesses"),
            grid=active,
            regime=regime,
        )
        sessions = ingest_sources(sources, grid=active, regime=regime)
        bundle = analyze_sessions(sessions, grid=active, regime=regime)
        distilled = distill_sessions(sessions, bundle, grid=active, regime=regime)
        return distilled.to_dict()

    if name == "session_brain_blueprint":
        sources = discover_all_sources(
            include_local=bool(arguments.get("include_local", True)),
            export_paths=arguments.get("export_paths"),
            harnesses=arguments.get("harnesses"),
            grid=active,
            regime=regime,
        )
        sessions = ingest_sources(sources, grid=active, regime=regime)
        bundle = analyze_sessions(sessions, grid=active, regime=regime)
        distilled = distill_sessions(sessions, bundle, grid=active, regime=regime)
        return build_org_brain_blueprint(
            sessions=sessions,
            bundle=bundle,
            distillation=distilled,
            privacy_tier=arguments.get("privacy_tier"),
            grid=active,
        )

    raise ValueError(f"Unknown tool '{name}'")


def handle_jsonrpc(request: dict[str, Any], *, grid: NodeGrid | None = None) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request object."""
    req_id = request.get("id")
    method = str(request.get("method", ""))
    params = request.get("params") if isinstance(request.get("params"), dict) else {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": _SERVER_NAME, "version": __version__},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": tool_definitions()},
        }
    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            output = dispatch_tool(tool_name, args, grid=grid)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(output, sort_keys=True)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, sort_keys=True)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -1, "message": f"Unsupported method '{method}'"},
    }


def serve_stdio(*, grid: NodeGrid | None = None) -> None:
    """Run newline-delimited JSON-RPC MCP server on stdio."""
    active = grid if grid is not None else load_grid()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(req, dict):
            continue
        resp = handle_jsonrpc(req, grid=active)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, sort_keys=True) + "\n")
            sys.stdout.flush()


def serve_http(host: str, port: int, *, grid: NodeGrid | None = None) -> None:
    """Run localhost JSON-RPC MCP server over HTTP."""
    active = grid if grid is not None else load_grid()
    max_req_bytes = int(active.const("max_http_request_bytes"))
    ok_status = int(active.const("analog_scale_max")) + int(active.const("analog_scale_max"))
    err_status = ok_status + ok_status

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length > max_req_bytes:
                self.send_response(err_status)
                self.end_headers()
                return
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                req = json.loads(body)
                resp = handle_jsonrpc(req, grid=active) or {"jsonrpc": "2.0", "result": {}}
                encoded = json.dumps(resp, sort_keys=True).encode("utf-8")
                self.send_response(ok_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            except json.JSONDecodeError:
                self.send_response(err_status)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer((host, port), _Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def manifest_path() -> Path:
    """Return path to server.json manifest."""
    return Path(__file__).resolve().parent.parent.parent / "server.json"
