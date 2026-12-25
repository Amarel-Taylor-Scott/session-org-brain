"""Exporters for Org Brain reports, interlinked Markdown wikis, GraphML, canonical JSON, and interactive HTML."""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .grid_runtime import NodeGrid, load_grid
from .models import AnalysisBundle

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_EM_DASH_CHAR = "\u2014"


def _plain_text(text: str) -> str:
    return text.replace(_EM_DASH_CHAR, " - ") if _EM_DASH_CHAR in text else text


def _slugify(text: str) -> str:
    cleaned = _SLUG_RE.sub("-", text.lower()).strip("-")
    return cleaned or "item"


def export_json_bundle(
    bundle: AnalysisBundle,
    out_path: str | Path,
    *,
    grid: NodeGrid | None = None,
) -> Path:
    """Export canonical sorted JSON containing the full Org Brain analysis and graph."""
    active = grid if grid is not None else load_grid()
    indent = int(active.const("json_indent"))
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = bundle.to_dict()
    payload["nodes"] = [n.to_dict() for n in bundle.nodes]
    payload["edges"] = [e.to_dict() for e in bundle.edges]
    target.write_text(
        json.dumps(payload, indent=indent, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return target


def export_markdown_report(bundle: AnalysisBundle, out_path: str | Path) -> Path:
    """Export a plain-word Markdown Org Brain intelligence dossier."""
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Session Org Brain Intelligence Report",
        "",
        "Your Org Brain is a combined graph and vector database built automatically from your coding agent sessions and chat exports.",
        "",
        "## Snapshot",
        "",
        f"- Analysis SHA-256: `{bundle.analysis_sha256}`",
        f"- Regime: `{bundle.regime}` (usable analog confidence floor: `{bundle.usable_confidence_0_100}/100`)",
        f"- Sessions analyzed: `{bundle.session_count}`",
        f"- Total turns: `{bundle.turn_count}` (`{bundle.user_prompt_count}` user prompts, `{bundle.assistant_response_count}` assistant responses)",
        f"- Graph size: `{len(bundle.nodes)}` nodes, `{len(bundle.edges)}` edges",
        f"- Fail-closed redactions applied: `{bundle.secret_redaction_count}` secret match(es), `{bundle.pii_redaction_count}` PII match(es)",
        "",
        "## Harness Coverage",
        "",
        "| Harness | Sessions | Turns | User Prompts | Assistant Responses |",
        "|---|---:|---:|---:|---:|",
    ]
    for hid, stats in sorted(bundle.harness_breakdown.items()):
        lines.append(
            f"| `{hid}` | {stats['sessions']} | {stats['turns']} | "
            f"{stats['user_prompts']} | {stats['assistant_responses']} |"
        )

    if bundle.cloud_synthesis_summary:
        lines.extend(["", "## Cloud Synthesis Summary", "", bundle.cloud_synthesis_summary])

    lines.extend(["", "## Top Topics", ""])
    if not bundle.topics:
        lines.append("No multi-turn topic clusters met the active clustering regime.")
    for topic in bundle.topics:
        lines.append(
            f"- **{topic.label}** (confidence `{topic.analog_score.confidence_0_100}/100`, "
            f"{topic.session_count} sessions, {topic.turn_count} turns, harnesses: {', '.join(topic.harnesses)})"
        )
        lines.append(f"  - Keywords: {', '.join(topic.keywords)}")

    lines.extend(["", "## Directions and Standing Directives", ""])
    if not bundle.directions:
        lines.append("No standing directions extracted.")
    for sig in bundle.directions:
        lines.append(
            f"- `[{sig.category}]` ({sig.analog_score.confidence_0_100}/100, `{sig.harness_id}`, "
            f"`{sig.timestamp_utc or 'undated'}`): {sig.statement}"
        )

    lines.extend(["", "## Ideas and Proposals", ""])
    if not bundle.ideas:
        lines.append("No idea signals extracted.")
    for idea in bundle.ideas:
        lines.append(
            f"- ({idea.analog_score.confidence_0_100}/100, `{idea.harness_id}`, "
            f"`{idea.timestamp_utc or 'undated'}`): {idea.statement}"
        )

    lines.extend(["", "## Repeated Questions and Friction", ""])
    if not bundle.repeated_questions:
        lines.append("No repeated questions crossed the active similarity threshold.")
    for rq in bundle.repeated_questions:
        lines.append(
            f"- **{rq.canonical_question}** (asked `{rq.occurrence_count}` times across "
            f"`{rq.session_count}` sessions, `{rq.unresolved_count}` unresolved, "
            f"confidence `{rq.analog_score.confidence_0_100}/100`, harnesses: {', '.join(rq.harnesses)})"
        )

    lines.extend(["", "## Direction Contentions and Shifts", ""])
    if not bundle.contentions:
        lines.append("No opposing direction contentions detected.")
    for cnt in bundle.contentions:
        lines.append(
            f"- **Shared concepts: {', '.join(cnt.shared_terms)}** (confidence `{cnt.analog_score.confidence_0_100}/100`)"
        )
        lines.append(f"  - Earlier (`{cnt.earlier_harness}`, `{cnt.earlier_utc or 'undated'}`): {cnt.earlier_statement}")
        lines.append(f"  - Later (`{cnt.later_harness}`, `{cnt.later_utc or 'undated'}`): {cnt.later_statement}")

    lines.extend(["", "## Top Observed Tools", ""])
    if not bundle.top_tools:
        lines.append("No tool invocations recorded in these sessions.")
    for item in bundle.top_tools:
        lines.append(f"- `{item['tool_name']}`: {item['count']} invocation(s)")

    target.write_text(_plain_text("\n".join(lines)) + "\n", encoding="utf-8")
    return target


def export_wiki_folder(bundle: AnalysisBundle, out_dir: str | Path) -> Path:
    """Export an interlinked Obsidian-compatible Markdown wiki representing the Org Brain."""
    root = Path(out_dir).expanduser().resolve()
    topics_dir = root / "topics"
    harnesses_dir = root / "harnesses"
    topics_dir.mkdir(parents=True, exist_ok=True)
    harnesses_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# Org Brain Knowledge Wiki",
        "",
        "Your Org Brain is a combined graph and vector database built automatically from multi-harness sessions.",
        "",
        f"- Analysis SHA-256: `{bundle.analysis_sha256}`",
        f"- Sessions: `{bundle.session_count}` | Turns: `{bundle.turn_count}`",
        f"- Usable Analog Confidence Floor: `{bundle.usable_confidence_0_100}/100`",
        "",
        "## Core Pages",
        "",
        "- [[directions]]",
        "- [[ideas]]",
        "- [[repeated-questions]]",
        "- [[contentions]]",
        "",
        "## Topics",
        "",
    ]
    for topic in bundle.topics:
        slug = _slugify(topic.label)
        index_lines.append(f"- [[topics/{slug}|{topic.label}]] ({topic.analog_score.confidence_0_100}/100)")
        t_lines = [
            f"# {topic.label}",
            "",
            f"- Topic ID: `{topic.topic_id}`",
            f"- Confidence: `{topic.analog_score.confidence_0_100}/100` ({topic.analog_score.reason})",
            f"- Sessions: `{topic.session_count}` | Turns: `{topic.turn_count}`",
            f"- Harnesses: {', '.join(f'[[harnesses/{_slugify(h)}|{h}]]' for h in topic.harnesses)}",
            f"- Keywords: {', '.join(topic.keywords)}",
            "",
            "## Evidence Snippets",
            "",
        ]
        for snip in topic.sample_snippets:
            t_lines.append(f"- {snip}")
        (topics_dir / f"{slug}.md").write_text(_plain_text("\n".join(t_lines)) + "\n", encoding="utf-8")

    index_lines.extend(["", "## Harnesses", ""])
    for hid, stats in sorted(bundle.harness_breakdown.items()):
        hslug = _slugify(hid)
        index_lines.append(f"- [[harnesses/{hslug}|{hid}]] ({stats['sessions']} sessions)")
        h_lines = [
            f"# Harness: {hid}",
            "",
            f"- Sessions: `{stats['sessions']}`",
            f"- Turns: `{stats['turns']}`",
            f"- User Prompts: `{stats['user_prompts']}`",
            f"- Assistant Responses: `{stats['assistant_responses']}`",
        ]
        (harnesses_dir / f"{hslug}.md").write_text("\n".join(h_lines) + "\n", encoding="utf-8")

    (root / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    dir_lines = ["# Directions and Standing Directives", ""]
    for sig in bundle.directions:
        dir_lines.append(
            f"- `[{sig.category}]` ({sig.analog_score.confidence_0_100}/100, "
            f"[[harnesses/{_slugify(sig.harness_id)}|{sig.harness_id}]]): {sig.statement}"
        )
    (root / "directions.md").write_text(_plain_text("\n".join(dir_lines)) + "\n", encoding="utf-8")

    idea_lines = ["# Ideas and Proposals", ""]
    for idea in bundle.ideas:
        idea_lines.append(
            f"- ({idea.analog_score.confidence_0_100}/100, "
            f"[[harnesses/{_slugify(idea.harness_id)}|{idea.harness_id}]]): {idea.statement}"
        )
    (root / "ideas.md").write_text(_plain_text("\n".join(idea_lines)) + "\n", encoding="utf-8")

    rq_lines = ["# Repeated Questions", ""]
    for rq in bundle.repeated_questions:
        rq_lines.append(
            f"- **{rq.canonical_question}** (asked `{rq.occurrence_count}` times, "
            f"`{rq.unresolved_count}` unresolved, confidence `{rq.analog_score.confidence_0_100}/100`)"
        )
    (root / "repeated-questions.md").write_text(_plain_text("\n".join(rq_lines)) + "\n", encoding="utf-8")

    cnt_lines = ["# Direction Contentions", ""]
    for cnt in bundle.contentions:
        cnt_lines.append(
            f"- **{', '.join(cnt.shared_terms)}** ({cnt.analog_score.confidence_0_100}/100): "
            f"`{cnt.earlier_statement}` vs `{cnt.later_statement}`"
        )
    (root / "contentions.md").write_text(_plain_text("\n".join(cnt_lines)) + "\n", encoding="utf-8")
    return root


def export_graphml(bundle: AnalysisBundle, out_path: str | Path) -> Path:
    """Export the unified Org Brain graph in standard GraphML XML format."""
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    ns = "http://graphml.graphdrawing.org/xmlns"
    root = ET.Element("graphml", {"xmlns": ns})
    for key_id, attr_for, attr_name, attr_type in (
        ("k_type", "node", "node_type", "string"),
        ("k_label", "node", "label", "string"),
        ("k_summary", "node", "summary", "string"),
        ("k_conf", "node", "confidence_0_100", "int"),
        ("k_rel", "edge", "relation", "string"),
        ("k_weight", "edge", "weight_0_100", "int"),
    ):
        ET.SubElement(
            root,
            "key",
            {"id": key_id, "for": attr_for, "attr.name": attr_name, "attr.type": attr_type},
        )
    graph = ET.SubElement(root, "graph", {"id": "org_brain", "edgedefault": "directed"})
    for node in bundle.nodes:
        nel = ET.SubElement(graph, "node", {"id": node.node_id})
        for kid, val in (
            ("k_type", node.node_type),
            ("k_label", node.label),
            ("k_summary", node.summary),
            ("k_conf", str(node.confidence_0_100)),
        ):
            data = ET.SubElement(nel, "data", {"key": kid})
            data.text = val
    for edge in bundle.edges:
        eel = ET.SubElement(
            graph,
            "edge",
            {"id": edge.edge_id, "source": edge.src_id, "target": edge.dst_id},
        )
        for kid, val in (("k_rel", edge.relation), ("k_weight", str(edge.weight_0_100))):
            data = ET.SubElement(eel, "data", {"key": kid})
            data.text = val
    tree = ET.ElementTree(root)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


def export_html_explorer(
    bundle: AnalysisBundle,
    out_path: str | Path,
    *,
    grid: NodeGrid | None = None,
) -> Path:
    """Export a zero-CDN self-contained interactive HTML Org Brain explorer."""
    active = grid if grid is not None else load_grid()
    max_nodes = int(active.const("max_graph_nodes_html"))
    max_edges = int(active.const("max_graph_edges_html"))
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    selected_nodes = list(bundle.nodes[:max_nodes])
    selected_ids = {n.node_id for n in selected_nodes}
    selected_edges = [
        e for e in bundle.edges if e.src_id in selected_ids and e.dst_id in selected_ids
    ][:max_edges]

    embedded_data: dict[str, Any] = {
        "analysis_sha256": bundle.analysis_sha256,
        "regime": bundle.regime,
        "usable_confidence_0_100": bundle.usable_confidence_0_100,
        "session_count": bundle.session_count,
        "turn_count": bundle.turn_count,
        "user_prompt_count": bundle.user_prompt_count,
        "assistant_response_count": bundle.assistant_response_count,
        "secret_redaction_count": bundle.secret_redaction_count,
        "harness_breakdown": bundle.harness_breakdown,
        "top_tools": bundle.top_tools,
        "directions": [d.to_dict() for d in bundle.directions],
        "ideas": [i.to_dict() for i in bundle.ideas],
        "topics": [t.to_dict() for t in bundle.topics],
        "repeated_questions": [q.to_dict() for q in bundle.repeated_questions],
        "contentions": [c.to_dict() for c in bundle.contentions],
        "nodes": [n.to_dict() for n in selected_nodes],
        "edges": [e.to_dict() for e in selected_edges],
    }
    safe_json = json.dumps(embedded_data, sort_keys=True).replace("</", "<\\/")
    title_html = html.escape("Session Org Brain Explorer")
    default_floor = bundle.usable_confidence_0_100

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title_html}</title>
<style>
  :root {{
    --bg: #f6f4ef;
    --surface: #ffffff;
    --ink: #17202a;
    --muted: #566573;
    --accent: #1b365d;
    --accent-soft: #e9eff7;
    --border: #dcd6ca;
    --warn: #9a3412;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }}
  header {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 20px 28px;
  }}
  header h1 {{
    margin: 0 0 6px 0;
    font-size: 24px;
    color: var(--accent);
  }}
  header p {{
    margin: 0;
    color: var(--muted);
    font-size: 14px;
  }}
  main {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 24px;
    display: grid;
    gap: 20px;
  }}
  .stats {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
  }}
  .stat-val {{
    font-size: 26px;
    font-weight: 700;
    color: var(--accent);
  }}
  .stat-label {{
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
  }}
  .controls input[type="search"] {{
    flex: 1 1 280px;
    padding: 9px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 14px;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .tab {{
    padding: 7px 14px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    cursor: pointer;
    font-size: 13px;
    color: var(--ink);
  }}
  .tab.active {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }}
  .grid-two {{
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 20px;
  }}
  @media (max-width: 900px) {{
    .grid-two {{ grid-template-columns: 1fr; }}
  }}
  canvas {{
    width: 100%;
    height: 420px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #fcfbf8;
    display: block;
  }}
  .list {{
    display: grid;
    gap: 10px;
    max-height: 520px;
    overflow-y: auto;
  }}
  .item {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    background: #fdfcfa;
  }}
  .item-head {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    align-items: center;
    margin-bottom: 4px;
    font-size: 12px;
    color: var(--muted);
  }}
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
    font-size: 11px;
  }}
  .pill.warn {{
    background: #ffedd5;
    color: var(--warn);
  }}
  footer {{
    padding: 16px 24px 32px;
    text-align: center;
    font-size: 12px;
    color: var(--muted);
  }}
</style>
</head>
<body>
<header>
  <h1>Session Org Brain Explorer</h1>
  <p>Combined graph and vector database built automatically from coding agent sessions and chat exports.</p>
</header>
<main>
  <section class="stats" id="stats"></section>
  <section class="card controls">
    <input id="search" type="search" placeholder="Search directions, topics, ideas, repeated questions, or contentions..." />
    <label for="confSlider">Analog Confidence Floor: <strong id="confVal">{default_floor}</strong>/100</label>
    <input id="confSlider" type="range" min="0" max="100" value="{default_floor}" />
  </section>
  <section class="grid-two">
    <div class="card">
      <div class="tabs" id="tabs"></div>
      <div class="list" id="panelList" style="margin-top: 14px;"></div>
    </div>
    <div class="card">
      <div class="item-head">
        <strong>Knowledge Graph</strong>
        <span id="graphMeta"></span>
      </div>
      <canvas id="graphCanvas" width="560" height="420"></canvas>
      <div id="nodeInspector" class="item" style="margin-top: 12px;">Click a node in the graph to inspect details.</div>
    </div>
  </section>
</main>
<footer id="receiptFooter"></footer>
<script id="orgBrainData" type="application/json">{safe_json}</script>
<script>
const DATA = JSON.parse(document.getElementById("orgBrainData").textContent);
const TABS = [
  ["directions", "Directions"],
  ["topics", "Topics"],
  ["ideas", "Ideas"],
  ["repeated_questions", "Repeated Questions"],
  ["contentions", "Contentions"]
];
let activeTab = "directions";
let minConf = Number(DATA.usable_confidence_0_100 || 70);
let queryText = "";

function renderStats() {{
  const cards = [
    ["Sessions", DATA.session_count],
    ["Turns", DATA.turn_count],
    ["Harnesses", Object.keys(DATA.harness_breakdown || {{}}).length],
    ["Topics", (DATA.topics || []).length],
    ["Directions", (DATA.directions || []).length],
    ["Repeated Qs", (DATA.repeated_questions || []).length]
  ];
  document.getElementById("stats").innerHTML = cards.map(([k, v]) =>
    `<div class="card"><div class="stat-val">${{v}}</div><div class="stat-label">${{k}}</div></div>`
  ).join("");
  document.getElementById("receiptFooter").textContent =
    `Regime: ${{DATA.regime}} | Analysis SHA-256: ${{DATA.analysis_sha256}} | Secrets Redacted: ${{DATA.secret_redaction_count}}`;
}}

function renderTabs() {{
  const el = document.getElementById("tabs");
  el.innerHTML = TABS.map(([id, label]) =>
    `<button class="tab ${{activeTab === id ? "active" : ""}}" data-tab="${{id}}">${{label}}</button>`
  ).join("");
  el.querySelectorAll(".tab").forEach(btn => {{
    btn.addEventListener("click", () => {{
      activeTab = btn.dataset.tab;
      renderTabs();
      renderList();
    }});
  }});
}}

function esc(str) {{
  return String(str || "").replace(/[&<>"]/g, ch => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[ch]));
}}

function renderList() {{
  const raw = DATA[activeTab] || [];
  const q = queryText.trim().toLowerCase();
  const filtered = raw.filter(item => {{
    const conf = item.analog_score ? item.analog_score.confidence_0_100 : 100;
    if (conf < minConf) return false;
    if (!q) return true;
    return JSON.stringify(item).toLowerCase().includes(q);
  }});
  const container = document.getElementById("panelList");
  if (!filtered.length) {{
    container.innerHTML = `<div class="item">No items match the current search and confidence floor (${{minConf}}/100).</div>`;
    return;
  }}
  container.innerHTML = filtered.map(item => {{
    const conf = item.analog_score ? item.analog_score.confidence_0_100 : 100;
    const reason = item.analog_score ? item.analog_score.reason : "";
    if (activeTab === "topics") {{
      return `<div class="item"><div class="item-head"><span>${{esc((item.harnesses || []).join(", "))}}</span><span class="pill">${{conf}}/100</span></div><strong>${{esc(item.label)}}</strong><div>${{esc((item.keywords || []).join(", "))}}</div><div style="font-size:12px;color:#566573;margin-top:4px;">${{esc(reason)}}</div></div>`;
    }}
    if (activeTab === "repeated_questions") {{
      return `<div class="item"><div class="item-head"><span>Asked ${{item.occurrence_count}}x (${{item.unresolved_count}} unresolved)</span><span class="pill ${{item.unresolved_count > 0 ? "warn" : ""}}">${{conf}}/100</span></div><strong>${{esc(item.canonical_question)}}</strong><div style="font-size:12px;color:#566573;margin-top:4px;">${{esc(reason)}}</div></div>`;
    }}
    if (activeTab === "contentions") {{
      return `<div class="item"><div class="item-head"><span>Shared: ${{esc((item.shared_terms || []).join(", "))}}</span><span class="pill warn">${{conf}}/100</span></div><div><strong>Earlier:</strong> ${{esc(item.earlier_statement)}}</div><div><strong>Later:</strong> ${{esc(item.later_statement)}}</div></div>`;
    }}
    return `<div class="item"><div class="item-head"><span>${{esc(item.harness_id)}} | ${{esc(item.category || item.kind)}}</span><span class="pill">${{conf}}/100</span></div><div>${{esc(item.statement)}}</div><div style="font-size:12px;color:#566573;margin-top:4px;">${{esc(reason)}}</div></div>`;
  }}).join("");
}}

const COLORS = {{
  harness: "#1b365d",
  topic: "#0f766e",
  direction: "#b45309",
  idea: "#4338ca",
  repeated_question: "#be123c",
  contention: "#9a3412",
  session: "#64748b",
  tool: "#334155"
}};

let positioned = [];
function drawGraph() {{
  const canvas = document.getElementById("graphCanvas");
  const ctx = canvas.getContext("2d");
  const nodes = DATA.nodes || [];
  const edges = DATA.edges || [];
  document.getElementById("graphMeta").textContent = `${{nodes.length}} nodes, ${{edges.length}} edges`;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const cx = canvas.width / 2;
  const cy = canvas.height / 2;
  const groups = {{}};
  nodes.forEach(n => {{ (groups[n.node_type] = groups[n.node_type] || []).push(n); }});
  const types = Object.keys(groups);
  positioned = [];
  const posById = {{}};
  types.forEach((t, ti) => {{
    const ringR = 55 + ((ti % 4) * 42);
    const arr = groups[t];
    arr.forEach((n, ni) => {{
      const ang = ((ni / Math.max(1, arr.length)) * Math.PI * 2) + (ti * 0.45);
      const x = cx + Math.cos(ang) * ringR * 1.15;
      const y = cy + Math.sin(ang) * ringR * 0.85;
      const entry = {{ node: n, x, y }};
      positioned.push(entry);
      posById[n.node_id] = entry;
    }});
  }});
  ctx.strokeStyle = "rgba(27,54,93,0.16)";
  ctx.lineWidth = 1;
  edges.forEach(e => {{
    const a = posById[e.src_id];
    const b = posById[e.dst_id];
    if (!a || !b) return;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }});
  positioned.forEach(p => {{
    ctx.fillStyle = COLORS[p.node.node_type] || "#475569";
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.node.node_type === "harness" ? 7 : 5, 0, Math.PI * 2);
    ctx.fill();
  }});
}}

document.getElementById("graphCanvas").addEventListener("click", ev => {{
  const rect = ev.target.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * (ev.target.width / rect.width);
  const sy = (ev.clientY - rect.top) * (ev.target.height / rect.height);
  let nearest = null;
  let bestDist = 18;
  for (const p of positioned) {{
    const d = Math.hypot(p.x - sx, p.y - sy);
    if (d < bestDist) {{ bestDist = d; nearest = p.node; }}
  }}
  if (nearest) {{
    document.getElementById("nodeInspector").innerHTML =
      `<div class="item-head"><span>${{esc(nearest.node_type)}}</span><span class="pill">${{nearest.confidence_0_100}}/100</span></div><strong>${{esc(nearest.label)}}</strong><div>${{esc(nearest.summary)}}</div>`;
  }}
}});

document.getElementById("search").addEventListener("input", ev => {{
  queryText = ev.target.value;
  renderList();
}});
document.getElementById("confSlider").addEventListener("input", ev => {{
  minConf = Number(ev.target.value);
  document.getElementById("confVal").textContent = String(minConf);
  renderList();
}});

renderStats();
renderTabs();
renderList();
drawGraph();
</script>
</body>
</html>
"""
    target.write_text(page, encoding="utf-8")
    return target
