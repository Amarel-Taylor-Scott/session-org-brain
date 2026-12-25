---
name: session-org-brain
description: Pure-stdlib framework that discovers local coding agent harness sessions (Codex, Claude Code, OpenCode, Antigravity, Gemini CLI, Goose, Hermes, Pi, OpenClaw, Cursor, Cline, Continue, Aider), chat/social exports (ChatGPT, Claude.ai, Gemini Takeout, Meta/Facebook, generic JSONL/Markdown), and PDF/DOCX/PPTX document dossiers, redacts secrets fail-closed, extracts directions, topics, ideas, repeated questions, timelines, affective/activation signals, deception indicators with benign alternatives, and fidelity-vs-realism profiles with 0-100 analog confidence, and persists a combined graph and vector Org Brain in SQLite with MCP and HTML/Wiki/GraphML exports.
---

# session-org-brain

Use this skill when discovering and analyzing sessions across coding agent harnesses and chat exports, generating an Org Brain (a combined graph and vector database), detecting standing directions, topic clusters, ideas, repeated questions, or direction contentions with continuous `0-100` analog confidence (`70` default usable floor), or querying the unified Org Brain over CLI or MCP.

## Guarantees

- Pure Python 3.10+ standard library only: zero external dependencies, zero local inference daemon calls, zero network calls by default.
- Bounded read-only discovery: respects `max_discovery_depth`, `max_file_bytes`, and SQLite read-only URI connections (`mode=ro`, fallback `immutable=1`) so live harnesses are never locked or mutated.
- Fail-closed secret redaction and NFKC + stealth-character canonicalization applied before storage or export.
- All thresholds, weights, patterns, bounds, and state transitions live in declarative JSON files under `config/` (`SESSION_ORG_BRAIN_GRID_PATH` and `SESSION_ORG_BRAIN_CONFIG_DIR` overrides supported).
- Append-only SHA-256 receipt chain inside SQLite WAL mode: multi-writer safe, never deletes prior records.

## CLI Reference

```bash
session-org-brain harnesses
session-org-brain grid-status --regime default
session-org-brain discover --export /path/to/exports
session-org-brain build --db /tmp/org_brain.sqlite --export /path/to/exports --report-md /tmp/report.md --html /tmp/explorer.html --wiki-dir /tmp/wiki --graphml /tmp/graph.graphml --json-out /tmp/bundle.json --distill-dir /tmp/distill --blueprint-out /tmp/blueprint.json --blueprint-html /tmp/blueprint.html
session-org-brain distill --out-dir /tmp/distill --export /path/to/exports
session-org-brain analyze-documents --path /path/to/dossiers --out-dir /tmp/narrative_pack --regime deep_discovery
session-org-brain grade-evals --scenarios /tmp/scenarios.jsonl --responses /tmp/responses.jsonl --out-dir /tmp/eval_pack --regime reasoning_audit
session-org-brain valuation-ledger --path /path/to/dossiers --bundle-id bundle_main --query "transfer fee cap" --regime deep_audit
session-org-brain micro-actions --path /path/to/dossiers --regime default
session-org-brain blueprint --out /tmp/blueprint.json --preview-html /tmp/blueprint.html --privacy-tier tier_1_abstract_blueprint
node runtimes/node/session-org-brain-scan.mjs --out /tmp/node_blueprint.json
session-org-brain query --db /tmp/org_brain.sqlite --query "deterministic configuration" --min-confidence 70
session-org-brain insights --db /tmp/org_brain.sqlite --kind repeated_question --min-confidence 65
session-org-brain graph --db /tmp/org_brain.sqlite --node-id harness:codex --max-hops 3
session-org-brain stats --db /tmp/org_brain.sqlite
session-org-brain receipts --db /tmp/org_brain.sqlite
session-org-brain conformance --root .
session-org-brain serve-mcp --transport stdio
session-org-brain serve-mcp --transport http --host 127.0.0.1 --port 8766
```

## Verification

```bash
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m session_org_brain conformance --root .
```
