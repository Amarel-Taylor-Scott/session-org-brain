# Session Org Brain

**Session Org Brain** discovers sessions and data exports across coding agents and AI harnesses, analyzes every prompt, turn, response, and tool event, and builds a unified **Org Brain**.

Your Org Brain is a combined graph and vector database that supercharges your bots and agents with faster answers, smarter responses, and more value from the first run.

Zero third-party Python dependencies. Pure Python 3.10+ standard library. Deterministic by default, with fail-closed secret redaction and continuous `0-100` analog confidence scoring (`70` default usable floor).

## What It Does Automatically

1. **Discovers Local Harnesses and Export Archives**
   Bounded, read-only auto-discovery scans local agent stores and user-provided export folders or `.zip` archives across 17 registered formats.
2. **Normalizes and Redacts Every Turn**
   Applies Unicode NFKC canonicalization, strips invisible stealth characters, and redacts API keys, GitHub tokens, AWS keys, JWTs, Bearer tokens, and private key blocks fail-closed before anything enters the Org Brain.
3. **Extracts Deep Multi-Harness Intelligence**
   - **Directions and Standing Directives**: constraints, strategic goals, architecture rules, and operating rules with earliest-to-latest provenance.
   - **Topics and Concept Clusters**: TF-IDF weighted keywords paired with deterministic 384-d signed-hash embeddings and session coherence scoring.
   - **Ideas and Proposals**: product concepts, prototypes, and architectural explorations harvested from user prompts.
   - **Repeated Questions and Recurring Friction**: clusters semantically or lexically repeated questions across sessions and harnesses, tracking resolved vs unresolved counts.
   - **Direction Contentions and Shifts**: flags opposing directives sharing core concepts with continuous `0-100` analog confidence.
   - **Tool and Harness Telemetry**: session counts, turn depth, harness coverage, and most-invoked tools.
4. **Persists a Combined Graph and Vector Database**
   Stores sessions, FTS5 full-text indexes, 384-d vectors, typed knowledge graph nodes and edges, and an append-only SHA-256 receipt chain inside one portable SQLite file (`WAL` mode, multi-writer safe, never deletes prior records).
5. **Exports Everywhere and Serves MCP**
   Generates an offline interactive HTML Org Brain explorer, a plain-word Markdown intelligence dossier, an interlinked Obsidian-compatible Markdown wiki, standard GraphML XML, canonical sorted JSON, and a pure-stdlib MCP server (`stdio` and localhost `http`).

## Supported Harnesses and Export Formats (19)

| Harness / Export | Adapter | Default Discovery / Input |
|---|---|---|
| OpenAI Codex CLI and App | `codex_jsonl` | `~/.codex/sessions/**/*.jsonl`, `~/.codex/history.jsonl` |
| Anthropic Claude Code | `claude_code_jsonl` | `~/.claude/projects/**/*.jsonl`, `~/.claude/history.jsonl` |
| OpenCode (v1 and v2 schemas) | `opencode_sqlite` | `~/.local/share/opencode/opencode.db` |
| Antigravity CLI and IDE | `antigravity_jsonl` | `~/.gemini/antigravity-cli/brain/*/transcript.jsonl`, `history.jsonl` |
| Gemini CLI | `gemini_cli_json` | `~/.gemini/tmp/*/chats/*.json` |
| Goose Agent | `goose_sqlite` | `~/.local/share/goose/sessions/sessions.db` |
| Hermes Agent | `hermes_sqlite` | `~/.hermes/state.db` |
| Pi Coding Agent | `pi_jsonl` | `~/.pi/agent/sessions/**/*.jsonl` |
| OpenClaw Agent | `openclaw_jsonl` | `~/.openclaw/agents/*/sessions/*.jsonl` |
| Cursor IDE | `cursor_vscdb` | `state.vscdb` (`cursorDiskKV` and `ItemTable`) |
| Cline and Roo Code | `cline_json` | `tasks/*/api_conversation_history.json`, `ui_messages.json` |
| Continue.dev | `continue_json` | `~/.continue/sessions/*.json` |
| Aider | `aider_markdown` | `.aider.chat.history.md` |
| ChatGPT Data Export | `chatgpt_export` | `conversations.json` or `.zip` export archive |
| Claude.ai Data Export | `claude_web_export` | `conversations.json` or `.zip` export archive |
| Gemini Takeout Export | `gemini_takeout` | `MyActivity.json` or `.zip` export archive |
| Meta Profile, Page, Group, and Messenger Export | `meta_export` | `facebook-*.zip` (JSON and HTML; cookies and security files excluded fail-closed) |
| PDF, DOCX, PPTX, and Text Document Dossiers | `document_dossier` | `.pdf`, `.docx`, `.pptx`, `.txt`, and extensionless OOXML archives via magic-byte sniffing |
| Generic Chat Transcripts | `generic_transcript` | Standard messages `.json`, `.jsonl`, `.zip`, or `.md` |

## Architecture

```text
Local Harnesses (~/.codex, ~/.claude, ~/.local/share/opencode, ...)
   + Export Archives (ChatGPT .zip, Claude.ai .zip, Gemini Takeout, JSONL, MD)
        |
        v
  [ discovery.py ]  Bounded read-only discovery & format sniffing
        |
        v
  [ adapters.py ]   17 schema-aware parsers + NFKC & fail-closed secret firewall
        |
        v
  [ analyzer.py ]   384-d deterministic embeddings, directions, topics, ideas,
                    repeated questions, contentions, typed knowledge graph
        |
        v
  [ brain_store.py ] SQLite combined graph and vector database + FTS5 + SHA-256 receipts
        |
        +---> [ exporters.py ]  HTML Explorer | Markdown Dossier | Wiki | GraphML | JSON
        +---> [ mcp_server.py ] MCP stdio / localhost HTTP for Codex, Claude Code, OpenCode
```

## Quick Start

Install from source (Python 3.10+, zero external dependencies):

```bash
pip install -e .
```

### 1. Discover Local Harnesses and Exports (Read-Only)

```bash
session-org-brain discover
session-org-brain discover --export ./examples/sample_exports
```

### 2. Build Your Org Brain and All Exports in One Command

```bash
session-org-brain build \
  --db ./org_brain.sqlite \
  --export ./examples/sample_exports \
  --report-md ./ORG_BRAIN_REPORT.md \
  --html ./org_brain_explorer.html \
  --wiki-dir ./org_brain_wiki \
  --graphml ./org_brain.graphml \
  --json-out ./org_brain_bundle.json
```

To run strictly against exported archives without scanning local home directories:

```bash
session-org-brain build \
  --no-local \
  --export ./examples/sample_exports \
  --db ./demo_brain.sqlite \
  --html ./demo_explorer.html
```

### 3. Query the Combined Graph and Vector Database

```bash
session-org-brain query --db ./org_brain.sqlite --query "deterministic configuration grid" --min-confidence 70
session-org-brain insights --db ./org_brain.sqlite --kind repeated_question --min-confidence 65
session-org-brain insights --db ./org_brain.sqlite --kind direction --min-confidence 70
session-org-brain insights --db ./org_brain.sqlite --kind contention --min-confidence 60
session-org-brain graph --db ./org_brain.sqlite --node-id harness:codex --max-hops 3
session-org-brain stats --db ./org_brain.sqlite
session-org-brain receipts --db ./org_brain.sqlite
```

### 4. Distill FAQs, Links, Packages, Prompt Challenges, and Knowledge Bits

Generate a complete distillation pack (`FAQ.md`, `ECOSYSTEM_DIRECTORY.md`, `SESSION_CHALLENGES.md`, `challenge_benchmark.jsonl`, and `org_brain_bits.jsonl` using the atomic `asked_as` / `level` / `kind` / `categories` Bit format):

```bash
session-org-brain distill \
  --export ./examples/sample_exports \
  --no-local \
  --out-dir ./distilled_pack
```

### 5. Local PC Blueprint Handoff (Privacy-Tiered Org Brain Blueprint)

Anyone can run a local scan on their own PC, inspect every exact field in an offline HTML preview, and generate a privacy-tiered Org Brain Blueprint showing which Bit packs will supercharge their Org Brain without sharing raw transcripts:

```bash
session-org-brain blueprint \
  --privacy-tier tier_1_abstract_blueprint \
  --out ./my_org_brain_blueprint.json \
  --preview-html ./my_blueprint_preview.html
```

Three declarative privacy tiers live in `config/blueprint_grid.json`:
- `tier_1_abstract_blueprint` (default, safest for sharing): anonymized workstream mix, harness mix, friction archetypes, public repos/packages/tools/domains, and ranked Bit pack recommendations. Zero raw text, zero paths.
- `tier_2_redacted_bits`: adds fail-closed secret and PII scrubbed candidate Bits for review before import.
- `tier_3_local_full_brain`: complete local graph metadata strictly for your own PC (`shareable_externally: false`).

### 6. Document Dossiers, Timelines, Affective Signals, and Fidelity vs. Realism

Ingest multi-page PDF, DOCX, PPTX, and text dossiers (including extensionless OOXML archives exported from cloud drives) to extract 5-phase story arcs, cross-document chronological timelines and anomalies, continuous `0-100` affective and activation/excitement trajectories, typed statements and interrogatory Q&A turns, deception/evasion/false-information indicators paired with mandatory benign alternative explanations, and a dual-axis **Fidelity vs. Realism** evaluation matrix with an offline interactive SVG scatter explorer:

```bash
session-org-brain analyze-documents \
  --path ./examples/sample_exports \
  --out-dir ./narrative_pack \
  --regime deep_discovery
```

Outputs: `NARRATIVE_INTELLIGENCE_REPORT.md`, `MASTER_TIMELINE.md`, `FIDELITY_VS_REALISM_MATRIX.csv`, `narrative_intelligence.json`, `narrative_challenge_benchmark.jsonl`, `narrative_bits.jsonl`, and `narrative_explorer.html`.

### 7. Multi-Window Cloud LLM Investigation Benchmarks, Reasoning Regimes, and Variation Matrices

Evaluate remote HTTPS cloud LLMs (zero local daemons) across 6 investigation window archetypes (`W1_end_to_end_dossier`, `W2_specific_time_window`, `W3_deception_and_contradiction`, `W4_affect_activation_coercion`, `W5_gap_honesty_abstention`, `W6_fidelity_vs_realism_and_interrogatory`), including dedicated `reasoning_audit` budgets (`max_output_tokens=3072`) with explicit `reasoning_token_exhaustion` detection, grade every trial deterministically across 6 continuous `0-100` analog dimensions, and automatically expand both failure-driven mutations and systematic framing-stance / perturbation variation matrices:

```bash
session-org-brain grade-evals \
  --scenarios ./scenarios.jsonl \
  --responses ./model_responses.jsonl \
  --out-dir ./eval_pack \
  --regime reasoning_audit
```

### 8. Multi-Currency Numeric Valuation Ledgers, Hybrid Multi-Hop Retrieval, Micro-Actions, and Hybrid Analog + Binary Decision Gates

Extract provenance-anchored multi-currency amounts (`HKD`, `USD`, `PHP`, `KES`, `TWD`, `GBP`, `EUR`, `CNY`, `SGD`, `AUD`) with proximity-weighted semantic buckets, normalized `low / base / high` exposure ranges, statutory cap-overage multiples, and cross-document numeric discrepancy pairs; extract chronological 6-channel micro-actions (`physical_movement_or_custody`, `communication_or_messaging`, `value_transfer_or_payment`, `entity_or_registration_change`, `formal_proceeding_or_filing`, `coercive_or_restrictive_control`); and evaluate records through a deterministic **Hybrid Analog (`0-100`) + Binary Hard-Gate (`TRUE/FALSE/UNKNOWN`) Decision Engine** with flip-condition counterfactuals:

```bash
session-org-brain valuation-ledger \
  --path ./examples/sample_exports \
  --bundle-id audit_bundle \
  --query "statutory cap fine transfer" \
  --regime deep_audit

session-org-brain micro-actions \
  --path ./examples/sample_exports \
  --regime default
```

### 9. Polyglot Native Runtimes (Python, Node.js, Rust, C++17)

Zero third-party packages across all four languages:

```bash
# Node.js 20+ portable local PC scanner (Windows / macOS / Linux, zero npm packages)
node runtimes/node/session-org-brain-scan.mjs --no-local --export ./examples/sample_exports --out /tmp/node_blueprint.json
node --test runtimes/node/test_scanner.mjs

# Rust zero-crate high-speed streaming scanner for multi-GB JSONL session logs
cargo test --manifest-path runtimes/rust/Cargo.toml
cargo run --release --manifest-path runtimes/rust/Cargo.toml -- examples/sample_exports/codex_demo_rollout.jsonl

# C++17 zero-dependency turbo scanner
g++ -O3 -std=c++17 runtimes/cpp/fast_session_scanner.cpp -o /tmp/fast_session_scanner
/tmp/fast_session_scanner examples/sample_exports/codex_demo_rollout.jsonl
```

### 10. Connect to Any Coding Agent Over MCP

Run the pure-stdlib MCP server over `stdio`:

```bash
session-org-brain serve-mcp --transport stdio
```

Exposed MCP tools:
- `session_brain_discover`
- `session_brain_build`
- `session_brain_query`
- `session_brain_traverse`
- `session_brain_insights`
- `session_brain_distill`
- `session_brain_blueprint`
- `session_brain_stats`
- `session_brain_receipts`
- `session_brain_grid_status`

## Configuration Grid and Regimes

Every threshold, dimension, similarity floor, depth cap, byte budget, and timeout lives in declarative JSON files under `config/`:

- `config/framework_grid.json`: `NodeGrid` axes, bounds, constraints, explicit `pipeline_states` and `pipeline_transitions`, `GridLedger` lifecycle (`represented -> applicable -> proposed -> dispatched -> evaluated -> verified -> promoted`), and 4 built-in regimes (`default`, `strict_audit`, `fast_triage`, `deep_discovery`).
- `config/harness_registry.json`: discovery roots, globs, environment overrides, and role aliases for all 19 formats.
- `config/analysis_taxonomy.json`: directive patterns, idea markers, question starters, polarity lists, stopwords, and continuous `0-100` analog scoring weights.
- `config/document_adapter_grid.json`: declarative page/section limits, OCR-page coverage thresholds, genre rules, and redaction-marker patterns for PDF, DOCX, PPTX, and text dossiers.
- `config/narrative_signal_grid.json`: declarative lexicons, weights, and thresholds for 5-phase story arcs, timelines, continuous `0-100` feelings/activation/excitement modeling, statement classes, deception indicators with benign alternatives, and dual-axis Fidelity vs. Realism calibration.
- `config/investigation_eval_grid.json`: declarative 6-axis `0-100` LLM grading weights, `reasoning_audit` token budgets, temporal-window leakage penalties, abstention rules, and failure-driven mutation templates for multi-window investigation suites.
- `config/numeric_ledger_grid.json`: declarative multi-currency extraction patterns, FX normalization map, semantic bucket lexicons, hybrid graph-hop retrieval weights, and framing/perturbation variation matrix axes.
- `config/decision_engine_grid.json`: declarative 6-channel micro-action classifiers, actor-role lexicons, analog (`0-100`) weights, binary hard-gate bonuses/vetoes, and 5-tier disposition thresholds.
- `config/redaction_rules.json`: stealth codepoints, secret firewall patterns, optional PII rules, and disallowed local inference daemon patterns.

Override the active regime on any command:

```bash
session-org-brain grid-status --regime strict_audit
session-org-brain build --db ./audit_brain.sqlite --regime strict_audit --no-local --export ./examples/sample_exports
```

## Optional Cloud Synthesis Slot (Zero Local Daemons)

By default, `inference_mode` is `deterministic_zero_llm`: the full framework runs offline with zero API keys and zero local model daemons. If an operator explicitly switches a custom grid cell to `cloud_openai_compat_https` or `cloud_anthropic_https` and passes `--cloud-synthesis`, only `https://` endpoints configured via environment variables are permitted. Local loopback inference endpoints are rejected fail-closed.

## Safety and Mechanical Verification

Run the test suite and all 8 mechanical conformance gates:

```bash
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m session_org_brain conformance --root .
```

The 8 mechanical gates verify:
1. `ZeroHardcodedValuesAstGate`: zero bare numeric literals outside `{-1, 0, 1, 0.0, 1.0}` in `src/session_org_brain/*.py`.
2. `StdlibOnlyImportGate`: zero third-party imports in `src/session_org_brain/*.py`.
3. `DomainAgnosticNamingGate`: zero industry-coupled symbols or filenames.
4. `ZeroEmDashGate`: zero em dashes across repository files.
5. `AbsoluteHomePathGate`: zero machine-specific home directory literals.
6. `SecretFirewallGate`: zero leaked tokens or credentials in the repository.
7. `AnalogEpistemicLanguageGate`: continuous `0-100` analog epistemic wording throughout.
8. `NoLocalOllamaGate`: zero references to local loopback inference endpoints.

## Works well with

- [prompt-atlas](https://github.com/Amarel-Taylor-Scott/prompt-atlas): uses the readers of this project to draw a map of every prompt you typed, by topic and week.
- [whole-review](https://github.com/Amarel-Taylor-Scott/whole-review): draws closing claims of your agent sessions at random and has each one checked with proof.

## License

MIT License. See `LICENSE` and `ATTRIBUTION_AND_PRIOR_ART.md`.
