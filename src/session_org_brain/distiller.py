"""Multi-axis session classifier, FAQ/ecosystem distiller, session challenge lab, and Knowledge Bit emitter."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .analyzer import clamp_analog, load_analysis_taxonomy, tokenize_terms
from .canonical import TextCanonicalizerAndFirewall, canonical_sha256, short_id
from .grid_runtime import NodeGrid, load_grid, load_json_config
from .models import AnalysisBundle, AnalogScore, CanonicalSession

_DISTILL_FILENAME = "distillation_taxonomy.json"
_URL_EXTRACT_RE = re.compile(r"https?://[^\s<>'\"`)\]]+", re.IGNORECASE)
_PIP_INSTALL_RE = re.compile(
    r"(?:pip3?\s+install|uv\s+(?:pip\s+install|add))\s+([a-zA-Z0-9_.\-\[\] ]+)",
    re.IGNORECASE,
)
_PY_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.MULTILINE)
_NPM_INSTALL_RE = re.compile(
    r"(?:npm\s+(?:install|i)|pnpm\s+add|bun\s+add|npx(?:\s+-y)?)\s+([@a-zA-Z0-9_.\-/ ]+)",
    re.IGNORECASE,
)
_CARGO_ADD_RE = re.compile(
    r"cargo\s+(?:add|install)\s+([a-zA-Z0-9_\- ]+)",
    re.IGNORECASE,
)
_CLI_TOKEN_RE = re.compile(r"\b([a-z][a-z0-9_+\-]{1,20})\b")
_PKG_CLEAN_RE = re.compile(r"^[@a-zA-Z0-9][@a-zA-Z0-9_.\-/]*$")
_EM_DASH_CHAR = "\u2014"


def load_distillation_taxonomy() -> dict[str, Any]:
    """Load declarative distillation rules, workstreams, friction archetypes, and limits."""
    return load_json_config(_DISTILL_FILENAME)


def _clean_plain(text: str) -> str:
    return text.replace(_EM_DASH_CHAR, " - ").strip()


def _sanitize_url(raw_url: str, min_chars: int) -> tuple[str, str] | None:
    cleaned = raw_url.rstrip(".,;:!?)>]}'\"")
    if len(cleaned) < min_chars:
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    host = parsed.netloc.lower()
    if "@" in host or "localhost" in host or host.startswith("127.") or host.startswith("192.168."):
        return None
    safe_path = parsed.path.rstrip("/")
    canonical_url = f"{parsed.scheme.lower()}://{host}{safe_path}"
    return (canonical_url, host)


@dataclass(frozen=True)
class FaqItem:
    """Distilled FAQ entry pairing a recurring question with its best verified answer or gap status."""

    faq_id: str
    question: str
    answer: str
    gap_status: str
    occurrence_count: int
    harnesses: tuple[str, ...]
    asked_as: tuple[str, ...]
    analog_score: AnalogScore

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["harnesses"] = list(self.harnesses)
        payload["asked_as"] = list(self.asked_as)
        payload["analog_score"] = self.analog_score.to_dict()
        return payload


@dataclass(frozen=True)
class SessionClassification:
    """Multi-axis classification of a single session across workstream, outcome, clarity, and friction."""

    session_id: str
    harness_id: str
    workstream: str
    secondary_workstreams: tuple[str, ...]
    outcome: str
    friction_archetypes: tuple[str, ...]
    turn_count: int
    prompt_clarity_0_100: int
    friction_0_100: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["secondary_workstreams"] = list(self.secondary_workstreams)
        payload["friction_archetypes"] = list(self.friction_archetypes)
        return payload


@dataclass(frozen=True)
class SessionChallengeCase:
    """Recreated prompting challenge card diagnosing friction and prescribing an upgraded Turn-0 prompt and Bits."""

    challenge_id: str
    session_id: str
    harness_id: str
    workstream: str
    archetype_id: str
    archetype_label: str
    original_prompt_excerpt: str
    diagnosis: str
    upgraded_prompt_blueprint: str
    required_turn0_bits: tuple[str, ...]
    estimated_turns_saved: int
    analog_score: AnalogScore

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["required_turn0_bits"] = list(self.required_turn0_bits)
        payload["analog_score"] = self.analog_score.to_dict()
        return payload


@dataclass(frozen=True)
class KnowledgeBit:
    """Atomic, provenance-backed Knowledge Bit compatible with Org Brain and Intel Bit stores."""

    id: str
    title: str
    text: str
    link: str
    kind: str
    topic: str
    level: int
    at: str
    by: str
    short: str
    asked_as: tuple[str, ...]
    other_names: tuple[str, ...]
    labels: tuple[str, ...]
    categories: tuple[str, ...]
    attributes: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "text": self.text,
            "link": self.link,
            "kind": self.kind,
            "topic": self.topic,
            "level": self.level,
            "at": self.at,
            "by": self.by,
            "short": self.short,
            "asked_as": list(self.asked_as),
            "other_names": list(self.other_names),
            "labels": list(self.labels),
            "categories": list(self.categories),
            "attributes": self.attributes,
        }


@dataclass(frozen=True)
class DistillationBundle:
    """Complete distilled knowledge pack: FAQs, ecosystem atlas, session classifications, challenges, and Bits."""

    distillation_sha256: str
    generated_date: str
    usable_confidence_0_100: int
    workstream_counts: dict[str, int]
    outcome_counts: dict[str, int]
    friction_archetype_counts: dict[str, int]
    faqs: tuple[FaqItem, ...]
    ecosystem: dict[str, Any]
    classifications: tuple[SessionClassification, ...]
    challenges: tuple[SessionChallengeCase, ...]
    knowledge_bits: tuple[KnowledgeBit, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "distillation_sha256": self.distillation_sha256,
            "generated_date": self.generated_date,
            "usable_confidence_0_100": self.usable_confidence_0_100,
            "workstream_counts": self.workstream_counts,
            "outcome_counts": self.outcome_counts,
            "friction_archetype_counts": self.friction_archetype_counts,
            "faqs": [item.to_dict() for item in self.faqs],
            "ecosystem": self.ecosystem,
            "classifications": [item.to_dict() for item in self.classifications],
            "challenges": [item.to_dict() for item in self.challenges],
            "knowledge_bits": [item.to_dict() for item in self.knowledge_bits],
        }


def _extract_ecosystem_atlas(
    sessions: list[CanonicalSession],
    *,
    distill_cfg: dict[str, Any],
    grid: NodeGrid,
) -> dict[str, Any]:
    limits = distill_cfg["limits"]
    min_url_chars = int(limits["min_url_chars"])
    domain_cats = {str(k).lower(): str(v) for k, v in distill_cfg.get("domain_categories", {}).items()}
    known_cli = set(str(c).lower() for c in distill_cfg.get("known_cli_tools", []))
    ignored_owners = set(str(o).lower() for o in distill_cfg.get("ignored_github_owners", []))
    ignored_pkgs = set(str(p).lower() for p in distill_cfg.get("ignored_package_names", []))

    link_counts: Counter[str] = Counter()
    link_harnesses: dict[str, set[str]] = defaultdict(set)
    domain_counts: Counter[str] = Counter()
    gh_profiles: Counter[str] = Counter()
    gh_repos: Counter[str] = Counter()
    pypi_pkgs: Counter[str] = Counter()
    npm_pkgs: Counter[str] = Counter()
    cargo_crates: Counter[str] = Counter()
    cli_tools: Counter[str] = Counter()
    corpus_terms: set[str] = set()

    min_tok_len = int(grid.const("min_token_length"))
    max_tok_len = int(grid.const("max_token_length"))
    stopwords = {str(w).lower() for w in load_analysis_taxonomy().get("stopwords", [])}

    for session in sessions:
        for turn in session.turns:
            text = turn.text or ""
            for raw_url in _URL_EXTRACT_RE.findall(text):
                sanitized = _sanitize_url(raw_url, min_url_chars)
                if sanitized is None:
                    continue
                url_clean, host = sanitized
                link_counts[url_clean] += 1
                link_harnesses[url_clean].add(session.harness_id)
                domain_counts[host] += 1
                if host in {"github.com", "www.github.com"}:
                    parts = [p for p in urlparse(url_clean).path.split("/") if p]
                    if parts:
                        owner = parts[0].strip()
                        if owner.lower() not in ignored_owners and _PKG_CLEAN_RE.match(owner):
                            gh_profiles[owner] += 1
                            if len(parts) > 1:
                                repo = parts[1].removesuffix(".git")
                                if _PKG_CLEAN_RE.match(repo):
                                    gh_repos[f"{owner}/{repo}"] += 1

            for match in _PIP_INSTALL_RE.findall(text):
                for tok in match.split():
                    if tok.startswith("-"):
                        continue
                    pkg = re.split(r"[=<>!~\[]", tok)[0].strip().lower()
                    if pkg and pkg not in ignored_pkgs and _PKG_CLEAN_RE.match(pkg):
                        pypi_pkgs[pkg] += 1
            for match in _PY_IMPORT_RE.findall(text):
                pkg = match.strip().lower()
                if pkg and pkg not in ignored_pkgs:
                    pypi_pkgs[pkg] += 1
            for match in _NPM_INSTALL_RE.findall(text):
                for tok in match.split():
                    if tok.startswith("-"):
                        continue
                    pkg = tok.split("@")[0] if not tok.startswith("@") else tok
                    pkg = pkg.strip().lower()
                    if pkg and pkg not in ignored_pkgs and _PKG_CLEAN_RE.match(pkg):
                        npm_pkgs[pkg] += 1
            for match in _CARGO_ADD_RE.findall(text):
                for tok in match.split():
                    if tok.startswith("-"):
                        continue
                    crate = tok.split("@")[0].strip().lower()
                    if crate and crate not in ignored_pkgs and _PKG_CLEAN_RE.match(crate):
                        cargo_crates[crate] += 1
            for tok in _CLI_TOKEN_RE.findall(text.lower()):
                if tok in known_cli:
                    cli_tools[tok] += 1
            for tev in turn.tool_events:
                cli_tools[tev.tool_name] += 1
            if turn.role == "user":
                corpus_terms.update(
                    tokenize_terms(text, stopwords=stopwords, min_len=min_tok_len, max_len=max_tok_len)
                )

    max_links = int(limits["max_links"])
    max_domains = int(limits["max_domains"])
    max_profiles = int(limits["max_github_profiles"])
    max_repos = int(limits["max_github_repos"])
    max_pkgs = int(limits["max_packages_per_ecosystem"])
    max_cli = int(limits["max_cli_tools"])

    recommendations: list[dict[str, Any]] = []
    for rec in distill_cfg.get("stack_recommendations", []):
        triggers = set(str(t).lower() for t in rec.get("if_any_terms", []))
        matched = sorted(triggers & corpus_terms)
        if matched:
            recommendations.append(
                {
                    "id": str(rec["id"]),
                    "tool": str(rec["tool"]),
                    "ecosystem": str(rec["ecosystem"]),
                    "link": str(rec["link"]),
                    "why": str(rec["why"]),
                    "matched_signals": matched,
                }
            )

    return {
        "links": [
            {
                "url": url,
                "count": cnt,
                "domain": urlparse(url).netloc.lower(),
                "category": domain_cats.get(urlparse(url).netloc.lower(), "reference"),
                "harnesses": sorted(link_harnesses[url]),
            }
            for url, cnt in sorted(link_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_links]
        ],
        "domains": [
            {
                "domain": dom,
                "count": cnt,
                "category": domain_cats.get(dom, "reference"),
            }
            for dom, cnt in sorted(domain_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_domains]
        ],
        "github_profiles": [
            {"profile": prof, "url": f"https://github.com/{prof}", "count": cnt}
            for prof, cnt in sorted(gh_profiles.items(), key=lambda kv: (-kv[1], kv[0]))[:max_profiles]
        ],
        "github_repos": [
            {"repo": repo, "url": f"https://github.com/{repo}", "count": cnt}
            for repo, cnt in sorted(gh_repos.items(), key=lambda kv: (-kv[1], kv[0]))[:max_repos]
        ],
        "pypi_packages": [
            {"package": pkg, "url": f"https://pypi.org/project/{pkg}/", "count": cnt}
            for pkg, cnt in sorted(pypi_pkgs.items(), key=lambda kv: (-kv[1], kv[0]))[:max_pkgs]
        ],
        "npm_packages": [
            {"package": pkg, "url": f"https://www.npmjs.com/package/{pkg}", "count": cnt}
            for pkg, cnt in sorted(npm_pkgs.items(), key=lambda kv: (-kv[1], kv[0]))[:max_pkgs]
        ],
        "cargo_crates": [
            {"crate": crate, "url": f"https://crates.io/crates/{crate}", "count": cnt}
            for crate, cnt in sorted(cargo_crates.items(), key=lambda kv: (-kv[1], kv[0]))[:max_pkgs]
        ],
        "cli_tools": [
            {"tool": tool, "count": cnt}
            for tool, cnt in sorted(cli_tools.items(), key=lambda kv: (-kv[1], kv[0]))[:max_cli]
        ],
        "recommended_useful_tools": recommendations,
    }


def _distill_faqs(
    sessions: list[CanonicalSession],
    bundle: AnalysisBundle,
    *,
    distill_cfg: dict[str, Any],
    grid: NodeGrid,
    usable_floor: int,
) -> tuple[FaqItem, ...]:
    limits = distill_cfg["limits"]
    max_faqs = int(limits["max_faqs"])
    max_ans = int(limits["faq_answer_max_chars"])
    max_asked = int(limits["max_asked_as_per_bit"])

    session_by_id = {s.session_id: s for s in sessions}
    faqs: list[FaqItem] = []

    for rq in bundle.repeated_questions[:max_faqs]:
        best_answer = ""
        for sid in rq.session_ids:
            sess = session_by_id.get(sid)
            if sess is None:
                continue
            for idx, turn in enumerate(sess.turns):
                if turn.role == "user" and rq.canonical_question.lower() in turn.text.lower():
                    if idx + 1 < len(sess.turns) and sess.turns[idx + 1].role == "assistant":
                        cand = _clean_plain(sess.turns[idx + 1].text)[:max_ans]
                        if len(cand) > len(best_answer):
                            best_answer = cand
        if best_answer:
            gap_status = "answered_in_sessions"
        else:
            gap_status = "needs_org_brain_bit"
            best_answer = (
                "No verified assistant answer was recorded in the ingested logs. "
                "Create a dedicated FAQ Bit in your Org Brain to resolve this recurring question at Turn 0."
            )
        faqs.append(
            FaqItem(
                faq_id=f"faq_{short_id(rq.cluster_id, grid=grid)}",
                question=_clean_plain(rq.canonical_question),
                answer=best_answer,
                gap_status=gap_status,
                occurrence_count=rq.occurrence_count,
                harnesses=rq.harnesses,
                asked_as=tuple(_clean_plain(v) for v in rq.variants[:max_asked]),
                analog_score=AnalogScore(
                    confidence_0_100=rq.analog_score.confidence_0_100,
                    usable_floor_0_100=usable_floor,
                    reason=f"{rq.analog_score.reason} FAQ status: {gap_status}.",
                ),
            )
        )
    return tuple(faqs)


def _classify_and_challenge_sessions(
    sessions: list[CanonicalSession],
    *,
    distill_cfg: dict[str, Any],
    grid: NodeGrid,
    usable_floor: int,
) -> tuple[
    dict[str, int],
    dict[str, int],
    dict[str, int],
    tuple[SessionClassification, ...],
    tuple[SessionChallengeCase, ...],
]:
    limits = distill_cfg["limits"]
    workstreams = {
        str(k): set(str(w).lower() for w in v)
        for k, v in distill_cfg.get("workstreams", {}).items()
    }
    outcome_markers = {
        str(k): [str(m).lower() for m in v]
        for k, v in distill_cfg.get("outcome_markers", {}).items()
    }
    archetypes = list(distill_cfg.get("friction_archetypes", []))
    min_tok_len = int(grid.const("min_token_length"))
    max_tok_len = int(grid.const("max_token_length"))
    stopwords = {str(w).lower() for w in load_analysis_taxonomy().get("stopwords", [])}

    clarity_base = float(limits["clarity_base_0_100"])
    clarity_bonus = float(limits["clarity_good_bonus"])
    clarity_penalty = float(limits["clarity_penalty_step"])
    fric_base = float(limits["friction_base_0_100"])
    fric_bonus = float(limits["friction_signal_bonus"])
    fric_thresh = int(limits["friction_high_threshold_0_100"])
    min_turns = int(limits["min_challenge_turns"])
    max_cls = int(limits["max_session_classifications"])
    max_ch = int(limits["max_challenges"])
    max_excerpt = int(limits["challenge_prompt_max_chars"])
    turns_saved_unit = int(limits["turns_saved_per_recurring_hit"])

    ws_counts: Counter[str] = Counter()
    out_counts: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()
    classifications: list[SessionClassification] = []
    challenges: list[SessionChallengeCase] = []

    for session in sessions:
        user_turns = [t for t in session.turns if t.role == "user" and t.text]
        all_text = "\n".join(t.text for t in session.turns if t.text)
        user_text = "\n".join(t.text for t in user_turns)
        lowered_user = user_text.lower()
        lowered_all = all_text.lower()
        tokens = set(tokenize_terms(all_text, stopwords=stopwords, min_len=min_tok_len, max_len=max_tok_len))

        ws_scores = [
            (ws_name, len(tokens & kw_set))
            for ws_name, kw_set in sorted(workstreams.items())
        ]
        ws_scores.sort(key=lambda kv: (-kv[1], kv[0]))
        primary_ws = ws_scores[0][0] if ws_scores and ws_scores[0][1] > 0 else "general_operations"
        secondary_ws = tuple(name for name, sc in ws_scores[1:] if sc > 0)[: int(grid.const("char_ngram_size"))]
        ws_counts[primary_ws] += 1

        ship_hits = sum(1 for m in outcome_markers.get("verified_ship", []) if m in lowered_all)
        fric_hits = sum(1 for m in outcome_markers.get("repeated_friction", []) if m in lowered_user)
        expl_hits = sum(1 for m in outcome_markers.get("exploratory", []) if m in lowered_user)

        if fric_hits > ship_hits and fric_hits > 0:
            outcome = "repeated_friction"
        elif ship_hits > 0:
            outcome = "verified_ship"
        elif expl_hits > 0:
            outcome = "exploratory"
        else:
            outcome = "iterative_progress"
        out_counts[outcome] += 1

        matched_arches: list[dict[str, Any]] = []
        for arch in archetypes:
            trig_hits = sum(1 for t in arch.get("triggers", []) if str(t).lower() in lowered_user)
            if trig_hits > 0:
                matched_arches.append({"arch": arch, "hits": trig_hits})
                arch_counts[str(arch["id"])] += 1
        matched_arches.sort(key=lambda item: (-int(item["hits"]), str(item["arch"]["id"])))

        clarity = clarity_base + (clarity_bonus if ship_hits > 0 else 0.0) - (float(len(matched_arches)) * clarity_penalty)
        friction = fric_base + (float(len(matched_arches)) * fric_bonus) + (fric_bonus if outcome == "repeated_friction" else 0.0)
        clarity_score = clamp_analog(clarity, grid)
        friction_score = clamp_analog(friction, grid)

        classifications.append(
            SessionClassification(
                session_id=session.session_id,
                harness_id=session.harness_id,
                workstream=primary_ws,
                secondary_workstreams=secondary_ws,
                outcome=outcome,
                friction_archetypes=tuple(str(item["arch"]["id"]) for item in matched_arches),
                turn_count=len(session.turns),
                prompt_clarity_0_100=clarity_score,
                friction_0_100=friction_score,
            )
        )

        if (
            len(session.turns) >= min_turns
            and matched_arches
            and friction_score >= fric_thresh
            and user_turns
        ):
            top_arch = matched_arches[0]["arch"]
            arch_id = str(top_arch["id"])
            substantive = [
                t for t in user_turns if not t.text.strip().startswith("/") and len(t.text.strip()) > int(grid.const("min_token_length"))
            ]
            chosen_turn = substantive[0] if substantive else user_turns[0]
            excerpt = _clean_plain(chosen_turn.text)[:max_excerpt]
            bit_kind = str(top_arch["recommended_bit_kind"])
            req_bits = (
                f"{bit_kind}:{primary_ws}",
                f"faq:{session.harness_id}_workflow",
            )
            est_saved = max(1, min(len(user_turns), len(matched_arches) * turns_saved_unit))
            challenges.append(
                SessionChallengeCase(
                    challenge_id=f"ch_{short_id(f'{session.session_id}|{arch_id}', grid=grid)}",
                    session_id=session.session_id,
                    harness_id=session.harness_id,
                    workstream=primary_ws,
                    archetype_id=arch_id,
                    archetype_label=str(top_arch["label"]),
                    original_prompt_excerpt=excerpt,
                    diagnosis=_clean_plain(str(top_arch["upgrade_advice"])),
                    upgraded_prompt_blueprint=_clean_plain(str(top_arch["prompt_scaffold"])),
                    required_turn0_bits=req_bits,
                    estimated_turns_saved=est_saved,
                    analog_score=AnalogScore(
                        confidence_0_100=friction_score,
                        usable_floor_0_100=usable_floor,
                        reason=(
                            f"Detected {len(matched_arches)} friction archetype(s) in {len(session.turns)} turns "
                            f"on '{session.harness_id}' ({primary_ws}); Turn-0 Bit injection saves ~{est_saved} turn(s)."
                        ),
                    ),
                )
            )

    classifications.sort(key=lambda c: (-c.friction_0_100, -c.turn_count, c.session_id))
    challenges.sort(key=lambda ch: (-ch.analog_score.confidence_0_100, -ch.estimated_turns_saved, ch.challenge_id))
    return (
        dict(sorted(ws_counts.items())),
        dict(sorted(out_counts.items())),
        dict(sorted(arch_counts.items())),
        tuple(classifications[:max_cls]),
        tuple(challenges[:max_ch]),
    )


def _emit_knowledge_bits(
    *,
    bundle: AnalysisBundle,
    faqs: tuple[FaqItem, ...],
    ecosystem: dict[str, Any],
    challenges: tuple[SessionChallengeCase, ...],
    distill_cfg: dict[str, Any],
    grid: NodeGrid,
    today: str,
) -> tuple[KnowledgeBit, ...]:
    limits = distill_cfg["limits"]
    max_bits = int(limits["max_bits"])
    max_asked = int(limits["max_asked_as_per_bit"])
    max_other = int(limits["max_other_names_per_bit"])
    bit_base = float(limits["bit_base_level_0_100"])
    bit_bonus = float(limits["bit_evidence_bonus"])
    title_max = int(grid.const("title_max_chars"))
    firewall = TextCanonicalizerAndFirewall()

    bits: list[KnowledgeBit] = []

    def safe_scrub(raw: str) -> str:
        return _clean_plain(firewall.scrub(raw, redact_secrets=True, redact_pii=True).clean_text)

    for faq in faqs:
        q_clean = safe_scrub(faq.question)
        a_clean = safe_scrub(faq.answer)
        bits.append(
            KnowledgeBit(
                id=f"bit:faq/{faq.faq_id}",
                title=f"FAQ: {q_clean}"[:title_max],
                text=f"Question: {q_clean}\nResolution: {a_clean}",
                link="",
                kind="faq",
                topic="recurring questions",
                level=faq.analog_score.confidence_0_100,
                at=today,
                by="session-org-brain",
                short=q_clean[:title_max],
                asked_as=tuple(safe_scrub(x) for x in faq.asked_as[:max_asked]),
                other_names=tuple(faq.harnesses[:max_other]),
                labels=("faq", faq.gap_status),
                categories=("recurring_questions",),
                attributes={
                    "occurrence_count": faq.occurrence_count,
                    "gap_status": faq.gap_status,
                    "harnesses": list(faq.harnesses),
                },
            )
        )

    for sig in bundle.directions:
        stmt = safe_scrub(sig.statement)
        kw_tuple = tuple(sig.keywords[:max_other])
        asked = (
            f"what is our standing rule for {' '.join(sig.keywords[: int(grid.const('char_ngram_size'))])}",
            f"which {sig.category} applies to {sig.harness_id}",
        )
        bits.append(
            KnowledgeBit(
                id=f"bit:rule/{sig.signal_id}",
                title=f"Standing Directive ({sig.category}): {stmt}"[:title_max],
                text=stmt,
                link="",
                kind="standing_rule",
                topic=sig.category,
                level=sig.analog_score.confidence_0_100,
                at=today,
                by="session-org-brain",
                short=stmt[:title_max],
                asked_as=asked[:max_asked],
                other_names=kw_tuple,
                labels=("standing_rule", sig.category, sig.polarity),
                categories=(sig.category,),
                attributes={
                    "harness_id": sig.harness_id,
                    "timestamp_utc": sig.timestamp_utc,
                    "polarity": sig.polarity,
                },
            )
        )

    for repo_entry in ecosystem.get("github_repos", []):
        repo = str(repo_entry["repo"])
        cnt = int(repo_entry["count"])
        lvl = clamp_analog(bit_base + (float(cnt) * bit_bonus), grid)
        bits.append(
            KnowledgeBit(
                id=f"bit:repo/{short_id(repo, grid=grid)}",
                title=f"GitHub Repo: {repo}",
                text=f"Repository {repo} was referenced {cnt} time(s) across ingested agent sessions.",
                link=str(repo_entry["url"]),
                kind="repo",
                topic="code repositories",
                level=lvl,
                at=today,
                by="session-org-brain",
                short=f"GitHub repo {repo} ({cnt} mentions)",
                asked_as=(
                    f"where is the repo {repo}",
                    f"which github repository handles {repo.split('/')[-1]}",
                ),
                other_names=(repo, repo.split("/")[-1]),
                labels=("github", "repo"),
                categories=("code_hosting",),
                attributes={"mentions": cnt, "repo": repo},
            )
        )

    for pkg_entry in ecosystem.get("pypi_packages", []):
        pkg = str(pkg_entry["package"])
        cnt = int(pkg_entry["count"])
        lvl = clamp_analog(bit_base + (float(cnt) * bit_bonus), grid)
        bits.append(
            KnowledgeBit(
                id=f"bit:pypi/{short_id(pkg, grid=grid)}",
                title=f"PyPI Package: {pkg}",
                text=f"Python package '{pkg}' appeared {cnt} time(s) across coding sessions.",
                link=str(pkg_entry["url"]),
                kind="package",
                topic="python ecosystem",
                level=lvl,
                at=today,
                by="session-org-brain",
                short=f"PyPI package {pkg} ({cnt} uses)",
                asked_as=(
                    f"which python package do we use for {pkg}",
                    f"how is {pkg} installed",
                ),
                other_names=(pkg, f"pip install {pkg}"),
                labels=("pypi", "python", "package"),
                categories=("package_registry",),
                attributes={"ecosystem": "pypi", "mentions": cnt},
            )
        )

    for rec in ecosystem.get("recommended_useful_tools", []):
        tool_name = str(rec["tool"])
        bits.append(
            KnowledgeBit(
                id=f"bit:tool/{rec['id']}",
                title=f"Recommended Tool: {tool_name} ({rec['ecosystem']})",
                text=f"{rec['why']} Matched session signals: {', '.join(rec['matched_signals'])}.",
                link=str(rec["link"]),
                kind="tool",
                topic="developer tooling",
                level=clamp_analog(bit_base + (float(len(rec["matched_signals"])) * bit_bonus), grid),
                at=today,
                by="session-org-brain",
                short=f"{tool_name}: {rec['why']}"[:title_max],
                asked_as=(
                    f"what tool helps with {rec['matched_signals'][0]}",
                    f"recommended {rec['ecosystem']} package for {tool_name}",
                ),
                other_names=(tool_name, str(rec["ecosystem"])),
                labels=("tool", "recommended", str(rec["ecosystem"])),
                categories=("developer_tooling",),
                attributes={"matched_signals": rec["matched_signals"]},
            )
        )

    for ch in challenges:
        bits.append(
            KnowledgeBit(
                id=f"bit:playbook/{ch.challenge_id}",
                title=f"Prompt Playbook ({ch.workstream}): {ch.archetype_label}"[:title_max],
                text=(
                    f"Diagnosis: {ch.diagnosis}\n"
                    f"Upgraded Turn-0 Prompt: {ch.upgraded_prompt_blueprint}\n"
                    f"Recommended Turn-0 Bits: {', '.join(ch.required_turn0_bits)}"
                ),
                link="",
                kind="playbook",
                topic=ch.workstream,
                level=ch.analog_score.confidence_0_100,
                at=today,
                by="session-org-brain",
                short=f"{ch.archetype_label} playbook ({ch.workstream})"[:title_max],
                asked_as=(
                    f"how to avoid {ch.archetype_id} in {ch.workstream}",
                    f"improved prompt pattern for {ch.workstream}",
                ),
                other_names=(ch.archetype_id, ch.workstream, ch.harness_id),
                labels=("playbook", "challenge", ch.workstream),
                categories=(ch.workstream,),
                attributes={
                    "estimated_turns_saved": ch.estimated_turns_saved,
                    "required_turn0_bits": list(ch.required_turn0_bits),
                },
            )
        )

    bits.sort(key=lambda b: (-b.level, b.kind, b.id))
    return tuple(bits[:max_bits])


def distill_sessions(
    sessions: list[CanonicalSession],
    bundle: AnalysisBundle,
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> DistillationBundle:
    """Distill FAQs, ecosystem catalogs, session classifications, prompt challenges, and Knowledge Bits."""
    active = grid if grid is not None else load_grid()
    cell = active.resolve_cell(regime=regime)
    usable_floor = int(cell["default_usable_confidence_0_100"])
    distill_cfg = load_distillation_taxonomy()
    ordered_sessions = sorted(sessions, key=lambda s: (s.started_utc, s.session_id))
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    ecosystem = _extract_ecosystem_atlas(ordered_sessions, distill_cfg=distill_cfg, grid=active)
    faqs = _distill_faqs(
        ordered_sessions,
        bundle,
        distill_cfg=distill_cfg,
        grid=active,
        usable_floor=usable_floor,
    )
    ws_counts, out_counts, arch_counts, classifications, challenges = _classify_and_challenge_sessions(
        ordered_sessions,
        distill_cfg=distill_cfg,
        grid=active,
        usable_floor=usable_floor,
    )
    knowledge_bits = _emit_knowledge_bits(
        bundle=bundle,
        faqs=faqs,
        ecosystem=ecosystem,
        challenges=challenges,
        distill_cfg=distill_cfg,
        grid=active,
        today=today,
    )
    digest = canonical_sha256(
        {
            "analysis_sha256": bundle.analysis_sha256,
            "workstream_counts": ws_counts,
            "outcome_counts": out_counts,
            "faq_ids": [f.faq_id for f in faqs],
            "challenge_ids": [c.challenge_id for c in challenges],
            "bit_ids": [b.id for b in knowledge_bits],
        }
    )
    return DistillationBundle(
        distillation_sha256=digest,
        generated_date=today,
        usable_confidence_0_100=usable_floor,
        workstream_counts=ws_counts,
        outcome_counts=out_counts,
        friction_archetype_counts=arch_counts,
        faqs=faqs,
        ecosystem=ecosystem,
        classifications=classifications,
        challenges=challenges,
        knowledge_bits=knowledge_bits,
    )


def export_distillation_pack(
    distillation: DistillationBundle,
    out_dir: str | Path,
    *,
    grid: NodeGrid | None = None,
) -> dict[str, str]:
    """Export FAQs, Ecosystem Directory, Session Challenges, Challenge Benchmark JSONL, and Intel-Ready Bits JSONL."""
    active = grid if grid is not None else load_grid()
    indent = int(active.const("json_indent"))
    root = Path(out_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    faq_lines = [
        "# Distilled Org Brain FAQs",
        "",
        f"- Distillation SHA-256: `{distillation.distillation_sha256}`",
        f"- Total FAQ clusters: `{len(distillation.faqs)}`",
        "",
    ]
    for item in distillation.faqs:
        faq_lines.extend(
            [
                f"## {item.question}",
                "",
                f"- Confidence: `{item.analog_score.confidence_0_100}/100` | Asked `{item.occurrence_count}` time(s) | Status: `{item.gap_status}` | Harnesses: {', '.join(item.harnesses)}",
                f"- Resolution: {item.answer}",
                "",
            ]
        )
    faq_md = root / "FAQ.md"
    faq_md.write_text("\n".join(faq_lines) + "\n", encoding="utf-8")

    eco = distillation.ecosystem
    eco_lines = [
        "# Ecosystem Directory: Links, GitHub Profiles, Repos, Packages, and Tools",
        "",
        "## GitHub Repositories",
        "",
    ]
    for item in eco.get("github_repos", []):
        eco_lines.append(f"- [{item['repo']}]({item['url']}) ({item['count']} mentions)")
    eco_lines.extend(["", "## GitHub Profiles", ""])
    for item in eco.get("github_profiles", []):
        eco_lines.append(f"- [{item['profile']}]({item['url']}) ({item['count']} mentions)")
    eco_lines.extend(["", "## PyPI Packages", ""])
    for item in eco.get("pypi_packages", []):
        eco_lines.append(f"- [{item['package']}]({item['url']}) ({item['count']} uses)")
    eco_lines.extend(["", "## npm Packages", ""])
    for item in eco.get("npm_packages", []):
        eco_lines.append(f"- [{item['package']}]({item['url']}) ({item['count']} uses)")
    eco_lines.extend(["", "## Cargo Crates", ""])
    for item in eco.get("cargo_crates", []):
        eco_lines.append(f"- [{item['crate']}]({item['url']}) ({item['count']} uses)")
    eco_lines.extend(["", "## CLI and Agent Tools", ""])
    for item in eco.get("cli_tools", []):
        eco_lines.append(f"- `{item['tool']}` ({item['count']} mentions)")
    eco_lines.extend(["", "## Recommended Useful Tools Matched to Your Sessions", ""])
    for item in eco.get("recommended_useful_tools", []):
        eco_lines.append(
            f"- **[{item['tool']}]({item['link']})** (`{item['ecosystem']}`): {item['why']} "
            f"(matched: {', '.join(item['matched_signals'])})"
        )
    eco_lines.extend(["", "## Top Sanitized Links", ""])
    for item in eco.get("links", []):
        eco_lines.append(f"- {item['url']} (`{item['category']}`, {item['count']} mentions)")
    eco_md = root / "ECOSYSTEM_DIRECTORY.md"
    eco_md.write_text("\n".join(eco_lines) + "\n", encoding="utf-8")

    ch_lines = [
        "# Prompting Session Challenge and Improvement Lab",
        "",
        "Each card diagnoses a real high-friction session, prescribes an upgraded Turn-0 prompt, and names the Org Brain Bits that eliminate repeated rework.",
        "",
        "## Workstream Distribution",
        "",
    ]
    for ws, cnt in sorted(distillation.workstream_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        ch_lines.append(f"- `{ws}`: {cnt} session(s)")
    ch_lines.extend(["", "## Outcome Distribution", ""])
    for out_k, cnt in sorted(distillation.outcome_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        ch_lines.append(f"- `{out_k}`: {cnt} session(s)")
    ch_lines.extend(["", "## Challenge Cards", ""])
    for ch in distillation.challenges:
        ch_lines.extend(
            [
                f"### {ch.archetype_label} (`{ch.workstream}` on `{ch.harness_id}`, confidence `{ch.analog_score.confidence_0_100}/100`)",
                "",
                f"- Original prompt excerpt: `{ch.original_prompt_excerpt}`",
                f"- Diagnosis: {ch.diagnosis}",
                f"- Upgraded Turn-0 prompt blueprint: {ch.upgraded_prompt_blueprint}",
                f"- Turn-0 Bits needed: {', '.join(f'`{b}`' for b in ch.required_turn0_bits)} (est. ~{ch.estimated_turns_saved} turn(s) saved)",
                "",
            ]
        )
    ch_md = root / "SESSION_CHALLENGES.md"
    ch_md.write_text("\n".join(ch_lines) + "\n", encoding="utf-8")

    bench_jsonl = root / "challenge_benchmark.jsonl"
    bench_lines = [
        json.dumps(
            {
                "task_id": ch.challenge_id,
                "workstream": ch.workstream,
                "harness_origin": ch.harness_id,
                "friction_archetype": ch.archetype_id,
                "prompt_scenario": ch.original_prompt_excerpt,
                "upgraded_prompt": ch.upgraded_prompt_blueprint,
                "required_turn0_bits": list(ch.required_turn0_bits),
                "confidence_0_100": ch.analog_score.confidence_0_100,
            },
            sort_keys=True,
        )
        for ch in distillation.challenges
    ]
    bench_jsonl.write_text("\n".join(bench_lines) + ("\n" if bench_lines else ""), encoding="utf-8")

    bits_jsonl = root / "org_brain_bits.jsonl"
    bit_lines = [json.dumps(bit.to_dict(), sort_keys=True) for bit in distillation.knowledge_bits]
    bits_jsonl.write_text("\n".join(bit_lines) + ("\n" if bit_lines else ""), encoding="utf-8")

    full_json = root / "distillation_bundle.json"
    full_json.write_text(
        json.dumps(distillation.to_dict(), indent=indent, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "faq_md": str(faq_md),
        "ecosystem_md": str(eco_md),
        "challenges_md": str(ch_md),
        "challenge_benchmark_jsonl": str(bench_jsonl),
        "org_brain_bits_jsonl": str(bits_jsonl),
        "distillation_json": str(full_json),
    }
