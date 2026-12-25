"""Privacy-tiered Org Brain Blueprint builder and interactive local review/handoff previewer."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analyzer import clamp_analog
from .canonical import canonical_sha256
from .distiller import DistillationBundle
from .grid_runtime import GridValidationError, NodeGrid, load_grid, load_json_config
from .models import AnalysisBundle, CanonicalSession

_BLUEPRINT_GRID_FILENAME = "blueprint_grid.json"


def load_blueprint_grid() -> dict[str, Any]:
    """Load declarative privacy tiers and Bit Pack recommendation mappings."""
    return load_json_config(_BLUEPRINT_GRID_FILENAME)


def build_org_brain_blueprint(
    *,
    sessions: list[CanonicalSession],
    bundle: AnalysisBundle,
    distillation: DistillationBundle,
    privacy_tier: str | None = None,
    grid: NodeGrid | None = None,
) -> dict[str, Any]:
    """Build a deterministic, privacy-tiered Org Brain Blueprint showing which Bits will help most."""
    active = grid if grid is not None else load_grid()
    bp_cfg = load_blueprint_grid()
    tiers = bp_cfg["privacy_tiers"]
    selected_tier = privacy_tier or str(bp_cfg["default_privacy_tier"])
    if selected_tier not in tiers:
        raise GridValidationError(
            f"Unknown privacy_tier '{selected_tier}'; valid={sorted(tiers.keys())}"
        )
    tier_spec = tiers[selected_tier]
    limits = bp_cfg["limits"]
    max_packs = int(limits["max_recommended_packs"])
    max_public = int(limits["max_top_public_items"])
    max_bits = int(limits["max_redacted_bits_in_blueprint"])
    scale_max = float(active.const("analog_scale_max"))

    total_sessions = max(1, len(sessions))
    workstream_ratios = {
        ws: clamp_analog((float(cnt) / float(total_sessions)) * scale_max, active)
        for ws, cnt in sorted(distillation.workstream_counts.items())
    }

    recommended_packs: list[dict[str, Any]] = []
    for pack in bp_cfg.get("bit_pack_catalog", []):
        ws_hits = sum(
            int(distillation.workstream_counts.get(str(ws), 0))
            for ws in pack.get("trigger_workstreams", [])
        )
        arch_hits = sum(
            int(distillation.friction_archetype_counts.get(str(a), 0))
            for a in pack.get("trigger_archetypes", [])
        )
        if ws_hits == 0 and arch_hits == 0:
            continue
        matched_bits = [
            bit for bit in distillation.knowledge_bits if bit.kind in set(pack.get("bit_kinds", []))
        ]
        est_turns_saved = max(1, arch_hits + len(matched_bits))
        priority_0_100 = clamp_analog(
            (
                (float(min(total_sessions, ws_hits + arch_hits)) / float(total_sessions))
                * scale_max
            ),
            active,
        )
        recommended_packs.append(
            {
                "pack_id": str(pack["pack_id"]),
                "title": str(pack["title"]),
                "summary": str(pack["summary"]),
                "bit_kinds": list(pack.get("bit_kinds", [])),
                "sessions_helped": min(total_sessions, ws_hits + arch_hits),
                "candidate_bit_count": len(matched_bits),
                "estimated_turns_saved": est_turns_saved,
                "priority_0_100": max(bundle.usable_confidence_0_100, priority_0_100),
            }
        )
    recommended_packs.sort(
        key=lambda p: (-int(p["priority_0_100"]), -int(p["sessions_helped"]), str(p["pack_id"]))
    )

    eco = distillation.ecosystem
    abstract_ecosystem = {
        "top_domains": eco.get("domains", [])[:max_public],
        "top_github_repos": eco.get("github_repos", [])[:max_public],
        "top_pypi_packages": eco.get("pypi_packages", [])[:max_public],
        "top_npm_packages": eco.get("npm_packages", [])[:max_public],
        "top_cargo_crates": eco.get("cargo_crates", [])[:max_public],
        "top_cli_tools": eco.get("cli_tools", [])[:max_public],
        "recommended_useful_tools": eco.get("recommended_useful_tools", [])[:max_public],
    }

    blueprint: dict[str, Any] = {
        "schema_id": "universal.org_brain_blueprint.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "privacy_tier": selected_tier,
        "privacy_guarantee": {
            "label": str(tier_spec["label"]),
            "shareable_externally": bool(tier_spec["shareable_externally"]),
            "includes_raw_text": bool(tier_spec["includes_raw_text"]),
            "includes_paths": bool(tier_spec["includes_paths"]),
            "includes_candidate_bits": bool(tier_spec["includes_candidate_bits"]),
            "description": str(tier_spec["description"]),
        },
        "org_profile_summary": {
            "session_count": bundle.session_count,
            "turn_count": bundle.turn_count,
            "user_prompt_count": bundle.user_prompt_count,
            "assistant_response_count": bundle.assistant_response_count,
            "secret_redactions_applied_locally": bundle.secret_redaction_count,
            "usable_confidence_0_100": bundle.usable_confidence_0_100,
            "harness_mix": bundle.harness_breakdown,
            "workstream_counts": distillation.workstream_counts,
            "workstream_share_0_100": workstream_ratios,
            "outcome_counts": distillation.outcome_counts,
            "friction_archetype_counts": distillation.friction_archetype_counts,
            "unresolved_faq_count": sum(
                1 for f in distillation.faqs if f.gap_status == "needs_org_brain_bit"
            ),
            "total_faq_count": len(distillation.faqs),
        },
        "recommended_bit_packs": recommended_packs[:max_packs],
        "public_stack_signals": abstract_ecosystem,
    }

    if bool(tier_spec["includes_candidate_bits"]):
        blueprint["candidate_bits"] = [
            bit.to_dict() for bit in distillation.knowledge_bits[:max_bits]
        ]

    if bool(tier_spec["includes_raw_text"]):
        blueprint["local_graph_summary"] = {
            "node_count": len(bundle.nodes),
            "edge_count": len(bundle.edges),
            "analysis_sha256": bundle.analysis_sha256,
            "distillation_sha256": distillation.distillation_sha256,
        }

    receipt_hash = canonical_sha256(
        {
            "schema_id": blueprint["schema_id"],
            "privacy_tier": selected_tier,
            "org_profile_summary": blueprint["org_profile_summary"],
            "recommended_bit_packs": blueprint["recommended_bit_packs"],
        }
    )
    blueprint["blueprint_sha256"] = receipt_hash
    return blueprint


def export_blueprint_json(
    blueprint: dict[str, Any],
    out_path: str | Path,
    *,
    grid: NodeGrid | None = None,
) -> Path:
    """Write canonical sorted Org Brain Blueprint JSON to disk."""
    active = grid if grid is not None else load_grid()
    indent = int(active.const("json_indent"))
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(blueprint, indent=indent, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return target


def export_blueprint_preview_html(
    blueprint: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Render a zero-CDN local HTML preview showing every exact byte before sharing a Blueprint."""
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_json = json.dumps(blueprint, sort_keys=True).replace("</", "<\\/")
    tier_label = html.escape(str(blueprint["privacy_guarantee"]["label"]))
    sha_hex = html.escape(str(blueprint.get("blueprint_sha256", "")))

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Org Brain Blueprint Preview</title>
<style>
  :root {{
    --bg: #f5f4ed;
    --surface: #ffffff;
    --ink: #17202a;
    --muted: #566573;
    --accent: #1b365d;
    --border: #dcd6ca;
    --soft: #e9eff7;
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
    padding: 22px 28px;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; color: var(--accent); }}
  header p {{ margin: 0; color: var(--muted); font-size: 14px; }}
  main {{
    max-width: 1120px;
    margin: 0 auto;
    padding: 24px;
    display: grid;
    gap: 18px;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
  }}
  .pill {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--soft);
    color: var(--accent);
    font-weight: 600;
    font-size: 12px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
  }}
  .btn {{
    display: inline-block;
    padding: 10px 16px;
    border-radius: 8px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: #fff;
    font-weight: 600;
    cursor: pointer;
    font-size: 14px;
    margin-right: 10px;
  }}
  .btn.secondary {{
    background: var(--surface);
    color: var(--accent);
  }}
  pre {{
    background: #fcfbf8;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    max-height: 420px;
    overflow: auto;
    font-size: 12px;
  }}
</style>
</head>
<body>
<header>
  <h1>Org Brain Blueprint Preview</h1>
  <p>Your Org Brain is a combined graph and vector database that supercharges your bots and agents. Inspect every field below before sharing this blueprint.</p>
</header>
<main>
  <section class="card">
    <div class="pill">{tier_label}</div>
    <p id="privacyDesc" style="margin-top: 10px;"></p>
    <div>
      <button class="btn" id="copyBtn">Copy Blueprint JSON</button>
      <button class="btn secondary" id="downloadBtn">Download Blueprint JSON</button>
      <span id="actionStatus" style="font-size: 13px; color: var(--muted);"></span>
    </div>
  </section>
  <section class="card">
    <h2 style="margin-top:0; font-size:18px; color:var(--accent);">Recommended Bit Packs for Your Org Brain</h2>
    <div class="grid" id="packs"></div>
  </section>
  <section class="card">
    <h2 style="margin-top:0; font-size:18px; color:var(--accent);">Detected Stack and Ecosystem Signals</h2>
    <div class="grid" id="stack"></div>
  </section>
  <section class="card">
    <h2 style="margin-top:0; font-size:18px; color:var(--accent);">Exact Blueprint Payload (Zero Hidden Fields)</h2>
    <p style="font-size:12px; color:var(--muted);">Blueprint SHA-256: <code>{sha_hex}</code></p>
    <pre id="rawJson"></pre>
  </section>
</main>
<script id="blueprintData" type="application/json">{safe_json}</script>
<script>
const BP = JSON.parse(document.getElementById("blueprintData").textContent);
const PRETTY = JSON.stringify(BP, null, 2);
document.getElementById("privacyDesc").textContent = BP.privacy_guarantee.description;
document.getElementById("rawJson").textContent = PRETTY;

function esc(s) {{
  return String(s || "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[c]));
}}

document.getElementById("packs").innerHTML = (BP.recommended_bit_packs || []).map(p => `
  <div class="card" style="padding:14px;">
    <div class="pill">Priority ${{p.priority_0_100}}/100</div>
    <h3 style="margin:8px 0 4px; font-size:15px;">${{esc(p.title)}}</h3>
    <p style="margin:0 0 8px; font-size:13px; color:var(--muted);">${{esc(p.summary)}}</p>
    <div style="font-size:12px;">Sessions helped: <strong>${{p.sessions_helped}}</strong> | Est. turns saved: <strong>${{p.estimated_turns_saved}}</strong></div>
  </div>
`).join("");

const stack = BP.public_stack_signals || {{}};
const blocks = [
  ["PyPI Packages", (stack.top_pypi_packages || []).map(x => `${{x.package}} (${{x.count}})` )],
  ["GitHub Repos", (stack.top_github_repos || []).map(x => `${{x.repo}} (${{x.count}})` )],
  ["CLI Tools", (stack.top_cli_tools || []).map(x => `${{x.tool}} (${{x.count}})` )],
  ["Domains", (stack.top_domains || []).map(x => `${{x.domain}} (${{x.count}})` )]
];
document.getElementById("stack").innerHTML = blocks.map(([title, items]) => `
  <div class="card" style="padding:14px;">
    <strong style="font-size:14px;">${{esc(title)}}</strong>
    <div style="font-size:12px; color:var(--muted); margin-top:6px;">${{items.length ? esc(items.slice(0, 10).join(", ")) : "None detected"}}</div>
  </div>
`).join("");

document.getElementById("copyBtn").addEventListener("click", async () => {{
  try {{
    await navigator.clipboard.writeText(PRETTY);
    document.getElementById("actionStatus").textContent = "Copied blueprint JSON to clipboard.";
  }} catch (err) {{
    document.getElementById("actionStatus").textContent = "Select the payload below to copy.";
  }}
}});

document.getElementById("downloadBtn").addEventListener("click", () => {{
  const blob = new Blob([PRETTY + "\\n"], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "org_brain_blueprint.json";
  a.click();
}});
</script>
</body>
</html>
"""
    target.write_text(page, encoding="utf-8")
    return target
