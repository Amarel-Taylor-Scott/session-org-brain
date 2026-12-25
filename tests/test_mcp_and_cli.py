"""Tests for CLI subcommands and MCP JSON-RPC 2.0 tool dispatch."""

from __future__ import annotations

import json
from pathlib import Path

from session_org_brain.cli import main
from session_org_brain.mcp_server import handle_jsonrpc

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO_ROOT / "examples" / "sample_exports"


def test_cli_full_pipeline(tmp_path: Path, capsys) -> None:
    db = tmp_path / "cli_brain.sqlite"
    md = tmp_path / "report.md"
    html = tmp_path / "explorer.html"
    wiki = tmp_path / "wiki"
    gml = tmp_path / "graph.graphml"
    jout = tmp_path / "bundle.json"

    assert main(["harnesses"]) == 0
    harnesses_out = json.loads(capsys.readouterr().out)
    assert len(harnesses_out["harnesses"]) == 17

    assert main(["grid-status", "--regime", "strict_audit"]) == 0
    grid_out = json.loads(capsys.readouterr().out)
    assert grid_out["resolved_cell"]["default_usable_confidence_0_100"] == 80

    assert main(["discover", "--no-local", "--export", str(SAMPLE_DIR)]) == 0
    disc_out = json.loads(capsys.readouterr().out)
    assert disc_out["count"] == 3

    assert (
        main(
            [
                "build",
                "--no-local",
                "--export",
                str(SAMPLE_DIR),
                "--db",
                str(db),
                "--report-md",
                str(md),
                "--html",
                str(html),
                "--wiki-dir",
                str(wiki),
                "--graphml",
                str(gml),
                "--json-out",
                str(jout),
            ]
        )
        == 0
    )
    build_out = json.loads(capsys.readouterr().out)
    assert build_out["ledger_state"] == "promoted"
    assert build_out["pipeline_history"][-1] == "verified"
    assert build_out["stats"]["sessions"] == 3
    assert md.is_file() and html.is_file() and (wiki / "index.md").is_file() and gml.is_file() and jout.is_file()

    assert main(["query", "--db", str(db), "--query", "SQLite WAL", "--min-confidence", "50"]) == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["result_count"] >= 1

    assert main(["graph", "--db", str(db), "--node-id", "harness:codex", "--max-hops", "2"]) == 0
    g_out = json.loads(capsys.readouterr().out)
    assert len(g_out["nodes"]) >= 2

    assert main(["insights", "--db", str(db), "--kind", "repeated_question", "--min-confidence", "50"]) == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert ins_out["count"] >= 1

    assert main(["stats", "--db", str(db)]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["counts"]["sessions"] == 3

    assert main(["receipts", "--db", str(db)]) == 0
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["count"] == 1


def test_mcp_jsonrpc_roundtrip(tmp_path: Path) -> None:
    init_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "session-org-brain"

    list_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert "session_brain_build" in tool_names
    assert "session_brain_query" in tool_names

    db = tmp_path / "mcp_brain.sqlite"
    build_resp = handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "session_brain_build",
                "arguments": {
                    "db_path": str(db),
                    "include_local": False,
                    "export_paths": [str(SAMPLE_DIR)],
                },
            },
        }
    )
    assert build_resp is not None
    assert build_resp["result"]["isError"] is False
    parsed_build = json.loads(build_resp["result"]["content"][0]["text"])
    assert parsed_build["analysis"]["session_count"] == 3

    query_resp = handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "session_brain_query",
                "arguments": {
                    "db_path": str(db),
                    "query": "secret leaks export",
                    "min_confidence_0_100": 50,
                },
            },
        }
    )
    assert query_resp is not None
    assert query_resp["result"]["isError"] is False
    parsed_query = json.loads(query_resp["result"]["content"][0]["text"])
    assert parsed_query["result_count"] >= 1
