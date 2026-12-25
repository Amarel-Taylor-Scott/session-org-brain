#!/usr/bin/env node
/**
 * Zero-dependency Node.js 20+ local PC scanner and Org Brain Blueprint emitter.
 * Discovers local coding agent sessions and exports, scrubs secrets fail-closed,
 * and emits a privacy-tiered universal.org_brain_blueprint.v1 JSON payload.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const CONFIG_DIR = path.resolve(__dirname, "..", "..", "config");

function loadJson(name) {
  return JSON.parse(fs.readFileSync(path.join(CONFIG_DIR, name), "utf8"));
}

function canonicalSha256(obj) {
  const sortKeys = (val) => {
    if (Array.isArray(val)) return val.map(sortKeys);
    if (val && typeof val === "object") {
      const out = {};
      for (const k of Object.keys(val).sort()) out[k] = sortKeys(val[k]);
      return out;
    }
    return val;
  };
  return crypto
    .createHash("sha256")
    .update(JSON.stringify(sortKeys(obj)))
    .digest("hex");
}

function expandHome(rawPath, homeOverride) {
  const base = homeOverride ? path.resolve(homeOverride) : os.homedir();
  if (rawPath.startsWith("~/")) return path.join(base, rawPath.slice(2));
  return path.resolve(rawPath);
}

function walkBounded(root, maxDepth, skipDirs, maxBytes, out = [], depth = 0) {
  if (!fs.existsSync(root)) return out;
  const st = fs.statSync(root);
  if (st.isFile()) {
    if (st.size <= maxBytes) out.push(root);
    return out;
  }
  if (!st.isDirectory() || depth > maxDepth) return out;
  for (const entry of fs.readdirSync(root, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    if (skipDirs.has(entry.name) || entry.name.startsWith(".git")) continue;
    const full = path.join(root, entry.name);
    if (entry.isDirectory()) {
      if (depth < maxDepth) walkBounded(full, maxDepth, skipDirs, maxBytes, out, depth + 1);
    } else if (entry.isFile()) {
      try {
        if (fs.statSync(full).size <= maxBytes) out.push(full);
      } catch {
        // Skip unreadable entries.
      }
    }
  }
  return out;
}

function compileSecretRules(redactionCfg) {
  return (redactionCfg.secret_patterns || []).map((rule) => ({
    id: rule.id,
    replacement: rule.replacement,
    re: new RegExp(rule.regex, "g"),
  }));
}

function scrubSecrets(text, secretRules) {
  let clean = String(text || "");
  let hits = 0;
  for (const rule of secretRules) {
    clean = clean.replace(rule.re, () => {
      hits += 1;
      return rule.replacement;
    });
  }
  return { clean, hits };
}

function extractTextFromRecord(obj) {
  if (!obj || typeof obj !== "object") return "";
  if (typeof obj.text === "string") return obj.text;
  if (typeof obj.display === "string") return obj.display;
  if (typeof obj.body === "string") return obj.body;
  if (typeof obj.prompt === "string") return obj.prompt;
  if (typeof obj.content === "string") return obj.content;
  if (obj.payload && typeof obj.payload === "object") {
    if (typeof obj.payload.last_agent_message === "string") return obj.payload.last_agent_message;
    if (Array.isArray(obj.payload.content)) {
      return obj.payload.content.map((p) => (p && typeof p.text === "string" ? p.text : "")).join("\n");
    }
  }
  if (obj.message && typeof obj.message === "object") {
    const c = obj.message.content;
    if (typeof c === "string") return c;
    if (Array.isArray(c)) {
      return c.map((p) => (p && typeof p.text === "string" ? p.text : "")).join("\n");
    }
  }
  return "";
}

function sanitizeUrl(raw) {
  const cleaned = raw.replace(/[.,;:!?)>\]}'"]+$/, "");
  try {
    const u = new URL(cleaned);
    if (u.protocol !== "http:" && u.protocol !== "https:") return null;
    const host = u.hostname.toLowerCase();
    if (!host || host === "localhost" || host.startsWith("127.") || host.startsWith("192.168.")) return null;
    return { host, url: `${u.protocol}//${host}${u.pathname.replace(/\/+$/, "")}` };
  } catch {
    return null;
  }
}

export function scanToBlueprint(options = {}) {
  const frameworkGrid = loadJson("framework_grid.json");
  const registry = loadJson("harness_registry.json");
  const distillCfg = loadJson("distillation_taxonomy.json");
  const bpCfg = loadJson("blueprint_grid.json");
  const redactionCfg = loadJson("redaction_rules.json");

  const regimeName = options.regime || frameworkGrid.default_regime;
  const cell = frameworkGrid.regimes[regimeName];
  const skipDirs = new Set(frameworkGrid.constants.skip_dir_names || []);
  const secretRules = compileSecretRules(redactionCfg);

  const discovered = [];
  const seenPaths = new Set();

  if (options.includeLocal !== false) {
    for (const h of registry.harnesses || []) {
      if (h.kind !== "local_harness") continue;
      if (h.adapter.endsWith("sqlite") || h.adapter === "cursor_vscdb") continue;
      for (const rawPath of h.default_paths || []) {
        const expanded = expandHome(rawPath, options.homeOverride);
        const files = walkBounded(expanded, cell.max_discovery_depth, skipDirs, cell.max_file_bytes);
        for (const f of files) {
          if (seenPaths.has(f)) continue;
          if (!/\.(jsonl|json|md)$/i.test(f)) continue;
          seenPaths.add(f);
          discovered.push({ harness: h.harness_id, filePath: f });
        }
      }
    }
  }

  for (const rawExport of options.exports || []) {
    const expanded = path.resolve(rawExport);
    const files = walkBounded(expanded, cell.max_discovery_depth, skipDirs, cell.max_file_bytes);
    for (const f of files) {
      if (seenPaths.has(f)) continue;
      if (!/\.(jsonl|json|md)$/i.test(f)) continue;
      seenPaths.add(f);
      discovered.push({ harness: "export", filePath: f });
    }
  }

  const knownCli = new Set((distillCfg.known_cli_tools || []).map((s) => s.toLowerCase()));
  const ignoredOwners = new Set((distillCfg.ignored_github_owners || []).map((s) => s.toLowerCase()));
  const ignoredPkgs = new Set((distillCfg.ignored_package_names || []).map((s) => s.toLowerCase()));
  const domainCats = distillCfg.domain_categories || {};

  const harnessMix = {};
  const workstreamCounts = {};
  const frictionCounts = {};
  const domainCounts = new Map();
  const repoCounts = new Map();
  const pypiCounts = new Map();
  const npmCounts = new Map();
  const cargoCounts = new Map();
  const cliCounts = new Map();
  const urlRe = /https?:\/\/[^\s<>'"`)\]]+/gi;
  const pipRe = /(?:pip3?\s+install|uv\s+(?:pip\s+install|add))\s+([a-zA-Z0-9_.\-\[\] ]+)/gi;
  const npmRe = /(?:npm\s+(?:install|i)|pnpm\s+add|bun\s+add|npx(?:\s+-y)?)\s+([@a-zA-Z0-9_.\-\/ ]+)/gi;
  const cargoRe = /cargo\s+(?:add|install)\s+([a-zA-Z0-9_\- ]+)/gi;

  let totalTurns = 0;
  let totalSecrets = 0;
  let totalQuestions = 0;

  for (const item of discovered) {
    const rawText = fs.readFileSync(item.filePath, "utf8");
    const texts = [];
    if (item.filePath.endsWith(".jsonl")) {
      for (const line of rawText.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const parsed = JSON.parse(trimmed);
          const t = extractTextFromRecord(parsed);
          if (t) texts.push(t);
        } catch {
          // Ignore malformed JSONL line.
        }
      }
    } else if (item.filePath.endsWith(".json")) {
      try {
        const parsed = JSON.parse(rawText);
        const walkJson = (node) => {
          if (!node) return;
          if (Array.isArray(node)) {
            for (const x of node) walkJson(x);
          } else if (typeof node === "object") {
            const t = extractTextFromRecord(node);
            if (t) texts.push(t);
            if (node.mapping && typeof node.mapping === "object") {
              for (const mv of Object.values(node.mapping)) {
                const parts = mv?.message?.content?.parts;
                if (Array.isArray(parts)) {
                  for (const p of parts) if (typeof p === "string") texts.push(p);
                }
              }
            }
            if (Array.isArray(node.chat_messages)) walkJson(node.chat_messages);
            if (Array.isArray(node.messages)) walkJson(node.messages);
          }
        };
        walkJson(parsed);
      } catch {
        // Ignore malformed JSON.
      }
    } else {
      texts.push(rawText);
    }

    if (!texts.length) continue;
    const hEntry = harnessMix[item.harness] || { sessions: 0, turns: 0 };
    hEntry.sessions += 1;
    hEntry.turns += texts.length;
    harnessMix[item.harness] = hEntry;
    totalTurns += texts.length;

    const combinedScrubbed = [];
    for (const chunk of texts) {
      const { clean, hits } = scrubSecrets(chunk, secretRules);
      totalSecrets += hits;
      combinedScrubbed.push(clean);
      if (clean.includes("?")) totalQuestions += 1;
    }
    const joined = combinedScrubbed.join("\n");
    const lowered = joined.toLowerCase();

    for (const rawUrl of joined.match(urlRe) || []) {
      const s = sanitizeUrl(rawUrl);
      if (!s) continue;
      domainCounts.set(s.host, (domainCounts.get(s.host) || 0) + 1);
      if (s.host === "github.com" || s.host === "www.github.com") {
        const parts = new URL(s.url).pathname.split("/").filter(Boolean);
        if (parts.length >= 2 && !ignoredOwners.has(parts[0].toLowerCase())) {
          const repo = `${parts[0]}/${parts[1].replace(/\.git$/, "")}`;
          repoCounts.set(repo, (repoCounts.get(repo) || 0) + 1);
        }
      }
    }

    for (const m of joined.matchAll(pipRe)) {
      for (const tok of m[1].split(/\s+/)) {
        if (!tok || tok.startsWith("-")) continue;
        const pkg = tok.split(/[=<>!~\[]/)[0].toLowerCase();
        if (pkg && !ignoredPkgs.has(pkg)) pypiCounts.set(pkg, (pypiCounts.get(pkg) || 0) + 1);
      }
    }
    for (const m of joined.matchAll(npmRe)) {
      for (const tok of m[1].split(/\s+/)) {
        if (!tok || tok.startsWith("-")) continue;
        const pkg = (tok.startsWith("@") ? tok : tok.split("@")[0]).toLowerCase();
        if (pkg && !ignoredPkgs.has(pkg)) npmCounts.set(pkg, (npmCounts.get(pkg) || 0) + 1);
      }
    }
    for (const m of joined.matchAll(cargoRe)) {
      for (const tok of m[1].split(/\s+/)) {
        if (!tok || tok.startsWith("-")) continue;
        const crate = tok.split("@")[0].toLowerCase();
        if (crate && !ignoredPkgs.has(crate)) cargoCounts.set(crate, (cargoCounts.get(crate) || 0) + 1);
      }
    }
    for (const tok of lowered.match(/\b[a-z][a-z0-9_+\-]{1,20}\b/g) || []) {
      if (knownCli.has(tok)) cliCounts.set(tok, (cliCounts.get(tok) || 0) + 1);
    }

    let bestWs = "general_operations";
    let bestScore = 0;
    for (const [ws, kws] of Object.entries(distillCfg.workstreams || {})) {
      let sc = 0;
      for (const kw of kws) if (lowered.includes(kw)) sc += 1;
      if (sc > bestScore) {
        bestScore = sc;
        bestWs = ws;
      }
    }
    workstreamCounts[bestWs] = (workstreamCounts[bestWs] || 0) + 1;

    for (const arch of distillCfg.friction_archetypes || []) {
      if ((arch.triggers || []).some((t) => lowered.includes(t.toLowerCase()))) {
        frictionCounts[arch.id] = (frictionCounts[arch.id] || 0) + 1;
      }
    }
  }

  const maxPublic = bpCfg.limits.max_top_public_items;
  const sortMap = (map, keyName) =>
    [...map.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, maxPublic)
      .map(([k, count]) => ({ [keyName]: k, count }));

  const totalSessions = Math.max(1, discovered.length);
  const packs = [];
  for (const pack of bpCfg.bit_pack_catalog || []) {
    const wsHits = (pack.trigger_workstreams || []).reduce((acc, w) => acc + (workstreamCounts[w] || 0), 0);
    const archHits = (pack.trigger_archetypes || []).reduce((acc, a) => acc + (frictionCounts[a] || 0), 0);
    if (wsHits === 0 && archHits === 0) continue;
    const rawPri = Math.round((Math.min(totalSessions, wsHits + archHits) / totalSessions) * 100);
    packs.push({
      pack_id: pack.pack_id,
      title: pack.title,
      summary: pack.summary,
      bit_kinds: pack.bit_kinds,
      sessions_helped: Math.min(totalSessions, wsHits + archHits),
      estimated_turns_saved: Math.max(1, archHits + wsHits),
      priority_0_100: Math.max(cell.default_usable_confidence_0_100, rawPri),
    });
  }
  packs.sort((a, b) => b.priority_0_100 - a.priority_0_100 || a.pack_id.localeCompare(b.pack_id));

  const tierSpec = bpCfg.privacy_tiers.tier_1_abstract_blueprint;
  const blueprint = {
    schema_id: "universal.org_brain_blueprint.v1",
    runtime: "nodejs_stdlib",
    generated_utc: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
    privacy_tier: "tier_1_abstract_blueprint",
    privacy_guarantee: {
      label: tierSpec.label,
      shareable_externally: tierSpec.shareable_externally,
      includes_raw_text: false,
      includes_paths: false,
      includes_candidate_bits: false,
      description: tierSpec.description,
    },
    org_profile_summary: {
      source_files_scanned: discovered.length,
      turn_count: totalTurns,
      question_turns_detected: totalQuestions,
      secret_redactions_applied_locally: totalSecrets,
      usable_confidence_0_100: cell.default_usable_confidence_0_100,
      harness_mix: harnessMix,
      workstream_counts: workstreamCounts,
      friction_archetype_counts: frictionCounts,
    },
    recommended_bit_packs: packs,
    public_stack_signals: {
      top_domains: sortMap(domainCounts, "domain").map((d) => ({
        ...d,
        category: domainCats[d.domain] || "reference",
      })),
      top_github_repos: sortMap(repoCounts, "repo").map((r) => ({
        ...r,
        url: `https://github.com/${r.repo}`,
      })),
      top_pypi_packages: sortMap(pypiCounts, "package"),
      top_npm_packages: sortMap(npmCounts, "package"),
      top_cargo_crates: sortMap(cargoCounts, "crate"),
      top_cli_tools: sortMap(cliCounts, "tool"),
    },
  };
  blueprint.blueprint_sha256 = canonicalSha256({
    schema_id: blueprint.schema_id,
    privacy_tier: blueprint.privacy_tier,
    org_profile_summary: blueprint.org_profile_summary,
    recommended_bit_packs: blueprint.recommended_bit_packs,
  });
  return blueprint;
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  const args = process.argv.slice(2);
  let includeLocal = true;
  const exportsList = [];
  let outPath = null;
  let homeOverride = null;
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === "--no-local") includeLocal = false;
    else if (args[i] === "--export" && args[i + 1]) exportsList.push(args[++i]);
    else if (args[i] === "--out" && args[i + 1]) outPath = args[++i];
    else if (args[i] === "--home-override" && args[i + 1]) homeOverride = args[++i];
  }
  const bp = scanToBlueprint({ includeLocal, exports: exportsList, homeOverride });
  const encoded = JSON.stringify(bp, null, 2) + "\n";
  if (outPath) {
    fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
    fs.writeFileSync(outPath, encoded, "utf8");
  }
  process.stdout.write(encoded);
}
