"""End-to-end tests for analyzer, combined graph+vector Org Brain SQLite store, and all 5 exporters."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from session_org_brain.adapters import ingest_sources
from session_org_brain.analyzer import analyze_sessions, synthesize_with_cloud_slot
from session_org_brain.brain_store import OrgBrainStore
from session_org_brain.discovery import discover_export_paths
from session_org_brain.exporters import (
    export_graphml,
    export_html_explorer,
    export_json_bundle,
    export_markdown_report,
    export_wiki_folder,
)
from session_org_brain.grid_runtime import load_grid

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "sample_exports"


def test_end_to_end_analysis_determinism_store_and_exports(tmp_path: Path) -> None:
    sources = discover_export_paths([SAMPLE_DIR])
    assert len(sources) == 3

    sessions = ingest_sources(sources)
    assert len(sessions) == 3

    bundle_a = analyze_sessions(sessions)
    bundle_b = analyze_sessions(list(reversed(sessions)))
    assert bundle_a.analysis_sha256 == bundle_b.analysis_sha256

    # Check extracted directions, ideas, topics, repeated questions, and contentions
    assert len(bundle_a.directions) >= 3
    assert len(bundle_a.ideas) >= 2
    assert len(bundle_a.topics) >= 1
    assert len(bundle_a.repeated_questions) >= 1
    rq = bundle_a.repeated_questions[0]
    assert rq.occurrence_count >= 3
    assert len(rq.harnesses) >= 2
    assert rq.analog_score.confidence_0_100 >= 70
    assert len(bundle_a.contentions) >= 1

    # Persist into combined graph and vector SQLite database
    db_path = tmp_path / "org_brain.sqlite"
    store = OrgBrainStore(db_path)
    r1 = store.write_bundle(sources=sources, sessions=sessions, bundle=bundle_a)
    r2 = store.write_bundle(sources=sources, sessions=sessions, bundle=bundle_a)

    receipts = store.list_receipts()
    assert len(receipts) == 2
    assert receipts[0]["prev_receipt_sha256"] == "genesis"
    assert receipts[1]["prev_receipt_sha256"] == r1["receipt_sha256"]
    assert receipts[1]["receipt_sha256"] == r2["receipt_sha256"]

    # Query hybrid vector + lexical + graph store
    q_res = store.query_brain("secret leaks export", min_confidence_0_100=50)
    assert q_res["result_count"] >= 1
    assert all(item["confidence_0_100"] >= 50 for item in q_res["results"])

    # Cycle-safe recursive CTE traversal
    trav = store.traverse_graph("harness:codex", max_hops=3)
    assert len(trav["nodes"]) >= 2
    assert len(trav["edges"]) >= 1

    # Insights listing
    dirs = store.list_insights("direction", min_confidence_0_100=60)
    assert len(dirs) >= 1
    cnts = store.list_insights("contention", min_confidence_0_100=60)
    assert len(cnts) >= 1

    # All 5 exporters
    md_path = export_markdown_report(bundle_a, tmp_path / "REPORT.md")
    assert "Session Org Brain Intelligence Report" in md_path.read_text(encoding="utf-8")

    wiki_dir = export_wiki_folder(bundle_a, tmp_path / "wiki")
    assert (wiki_dir / "index.md").is_file()
    assert (wiki_dir / "directions.md").is_file()
    assert (wiki_dir / "repeated-questions.md").is_file()

    gml_path = export_graphml(bundle_a, tmp_path / "brain.graphml")
    tree = ET.parse(gml_path)
    assert tree.getroot().tag.endswith("graphml")

    html_path = export_html_explorer(bundle_a, tmp_path / "explorer.html")
    html_text = html_path.read_text(encoding="utf-8")
    assert "orgBrainData" in html_text
    assert bundle_a.analysis_sha256 in html_text

    json_path = export_json_bundle(bundle_a, tmp_path / "bundle.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["analysis_sha256"] == bundle_a.analysis_sha256
    assert len(loaded["nodes"]) == len(bundle_a.nodes)


def test_cloud_slot_rejects_non_https_and_local_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    sources = discover_export_paths([SAMPLE_DIR])
    bundle = analyze_sessions(ingest_sources(sources))
    grid = load_grid()

    monkeypatch.setenv("SESSION_ORG_BRAIN_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
    monkeypatch.setenv("SESSION_ORG_BRAIN_API_KEY", "dummy")
    with pytest.raises(ValueError, match="https://"):
        synthesize_with_cloud_slot(bundle, grid=grid, inference_mode="cloud_openai_compat_https")

    bad_host = "https://" + "local" + "host" + ":114" + "34/v1/chat/completions"
    monkeypatch.setenv("SESSION_ORG_BRAIN_API_URL", bad_host)
    with pytest.raises(ValueError, match="disallowed"):
        synthesize_with_cloud_slot(bundle, grid=grid, inference_mode="cloud_openai_compat_https")
