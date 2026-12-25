"""Tests for multi-axis session distillation, Intel-compatible Knowledge Bits, and privacy-tiered Org Brain Blueprints."""

from __future__ import annotations

import json
from pathlib import Path

from session_org_brain.adapters import ingest_sources
from session_org_brain.analyzer import analyze_sessions
from session_org_brain.blueprint import (
    build_org_brain_blueprint,
    export_blueprint_json,
    export_blueprint_preview_html,
)
from session_org_brain.cli import main
from session_org_brain.discovery import discover_export_paths
from session_org_brain.distiller import distill_sessions, export_distillation_pack
from session_org_brain.mcp_server import handle_jsonrpc


def test_distiller_ecosystem_faqs_challenges_and_intel_bits(tmp_path: Path) -> None:
    sample = tmp_path / "polyglot_session.jsonl"
    rows = [
        {
            "session_id": "s_rich_1",
            "harness": "codex",
            "role": "user",
            "timestamp": "2026-12-20T10:00:00Z",
            "content": (
                "Always check https://github.com/example-org/sample-brain and run "
                "pip install pytest duckdb plus npm install playwright and cargo add serde. "
                "Why did you stop doing verification again? How do we prevent secret leaks during export?"
            ),
        },
        {
            "session_id": "s_rich_1",
            "harness": "codex",
            "role": "assistant",
            "timestamp": "2026-12-20T10:01:00Z",
            "content": "Verified with pytest and fail-closed redaction rules.",
        },
        {
            "session_id": "s_rich_2",
            "harness": "claude_code",
            "role": "user",
            "timestamp": "2026-12-21T10:00:00Z",
            "content": (
                "How do we prevent secret leaks during export? Also hit rate limit 429 on https://api.github.com/repos?token=secret123 "
                "when running gh and wrangler. Is it working yet?"
            ),
        },
        {
            "session_id": "s_rich_2",
            "harness": "claude_code",
            "role": "assistant",
            "timestamp": "2026-12-21T10:02:00Z",
            "content": "Added query-string stripping and rate-limit backoff; all checks passed.",
        },
    ]
    sample.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    sources = discover_export_paths([sample])
    sessions = ingest_sources(sources)
    bundle = analyze_sessions(sessions)
    distilled = distill_sessions(sessions, bundle)

    # FAQs
    assert len(distilled.faqs) >= 1
    assert any("secret leaks" in f.question.lower() for f in distilled.faqs)

    # Ecosystem atlas (query secrets stripped!)
    eco = distilled.ecosystem
    assert any(r["repo"] == "example-org/sample-brain" for r in eco["github_repos"])
    assert any(p["profile"] == "example-org" for p in eco["github_profiles"])
    assert any(p["package"] == "pytest" for p in eco["pypi_packages"])
    assert any(p["package"] == "playwright" for p in eco["npm_packages"])
    assert any(c["crate"] == "serde" for c in eco["cargo_crates"])
    assert any(t["tool"] == "wrangler" for t in eco["cli_tools"])
    assert all("token=secret123" not in link["url"] for link in eco["links"])
    assert len(eco["recommended_useful_tools"]) >= 1

    # Session classification + challenge improvement cards
    assert len(distilled.classifications) == 2
    assert len(distilled.challenges) >= 1

    # Intel-compatible Knowledge Bits schema check
    assert len(distilled.knowledge_bits) >= 3
    required_bit_keys = {
        "id", "title", "text", "link", "kind", "topic", "level", "at",
        "by", "short", "asked_as", "other_names", "labels", "categories", "attributes",
    }
    for bit in distilled.knowledge_bits:
        d = bit.to_dict()
        assert required_bit_keys.issubset(d.keys())
        assert 0 <= d["level"] <= 100

    # Export pack files
    files = export_distillation_pack(distilled, tmp_path / "distill_out")
    for p in files.values():
        assert Path(p).is_file()

    # Privacy-tiered Blueprint verification
    bp_t1 = build_org_brain_blueprint(
        sessions=sessions,
        bundle=bundle,
        distillation=distilled,
        privacy_tier="tier_1_abstract_blueprint",
    )
    assert bp_t1["privacy_guarantee"]["shareable_externally"] is True
    assert bp_t1["privacy_guarantee"]["includes_raw_text"] is False
    assert "candidate_bits" not in bp_t1
    assert len(bp_t1["recommended_bit_packs"]) >= 1

    bp_t2 = build_org_brain_blueprint(
        sessions=sessions,
        bundle=bundle,
        distillation=distilled,
        privacy_tier="tier_2_redacted_bits",
    )
    assert bp_t2["privacy_guarantee"]["includes_candidate_bits"] is True
    assert len(bp_t2["candidate_bits"]) >= 1

    bp_json = export_blueprint_json(bp_t1, tmp_path / "blueprint.json")
    bp_html = export_blueprint_preview_html(bp_t1, tmp_path / "blueprint_preview.html")
    assert bp_json.is_file()
    assert bp_t1["blueprint_sha256"] in bp_html.read_text(encoding="utf-8")


def test_cli_and_mcp_distill_and_blueprint(tmp_path: Path, capsys) -> None:
    sample_dir = Path(__file__).resolve().parent.parent / "examples" / "sample_exports"
    out_dir = tmp_path / "cli_distill"
    bp_out = tmp_path / "cli_bp.json"
    bp_html = tmp_path / "cli_bp.html"

    assert main(["distill", "--no-local", "--export", str(sample_dir), "--out-dir", str(out_dir)]) == 0
    d_out = json.loads(capsys.readouterr().out)
    assert d_out["knowledge_bits"] >= 1
    assert Path(d_out["files"]["org_brain_bits_jsonl"]).is_file()

    assert (
        main(
            [
                "blueprint",
                "--no-local",
                "--export",
                str(sample_dir),
                "--out",
                str(bp_out),
                "--preview-html",
                str(bp_html),
                "--privacy-tier",
                "tier_2_redacted_bits",
            ]
        )
        == 0
    )
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["privacy_tier"] == "tier_2_redacted_bits"
    assert bp_out.is_file() and bp_html.is_file()

    mcp_bp = handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "session_brain_blueprint",
                "arguments": {
                    "include_local": False,
                    "export_paths": [str(sample_dir)],
                    "privacy_tier": "tier_1_abstract_blueprint",
                },
            },
        }
    )
    assert mcp_bp is not None and mcp_bp["result"]["isError"] is False
    parsed = json.loads(mcp_bp["result"]["content"][0]["text"])
    assert parsed["schema_id"] == "universal.org_brain_blueprint.v1"
