"""Universal multi-currency numeric ledger, hybrid section retrieval, and variation matrix engine.

Strictly pure Python stdlib, domain-agnostic, and grid-governed via
config/numeric_ledger_grid.json.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .canonical import short_id
from .document_adapters import DocumentRecord, DocumentSection
from .grid_runtime import NodeGrid, load_grid, load_json_config
from .investigation_eval import InvestigationScenario

_LEDGER_GRID_FILENAME = "numeric_ledger_grid.json"
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_ISO_DATE_RE = re.compile(r"\b((?:19|20)[0-9]{2})(?:[-/.]([0-1][0-9])(?:[-/.]([0-3][0-9]))?)?\b")


@dataclass(frozen=True)
class NumericAmountEntry:
    """Single provenance-anchored monetary amount extracted from a document section."""

    entry_id: str
    doc_id: str
    doc_title: str
    section_heading: str
    page_start: int
    raw_token: str
    currency_code: str
    native_amount: float
    usd_equivalent: float
    hkd_equivalent: float
    bucket: str
    context_quote: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "section_heading": self.section_heading,
            "page_start": self.page_start,
            "raw_token": self.raw_token,
            "currency_code": self.currency_code,
            "native_amount": self.native_amount,
            "usd_equivalent": self.usd_equivalent,
            "hkd_equivalent": self.hkd_equivalent,
            "bucket": self.bucket,
            "context_quote": self.context_quote,
        }


@dataclass(frozen=True)
class ValuationBundleSummary:
    """Aggregated multi-currency valuation, exposure range, and discrepancy summary."""

    bundle_id: str
    bundle_label: str
    doc_count: int
    entry_count: int
    unique_entry_count: int
    currency_native_totals: dict[str, float]
    bucket_usd_totals: dict[str, float]
    bucket_hkd_totals: dict[str, float]
    exposure_low_usd: float
    exposure_base_usd: float
    exposure_high_usd: float
    exposure_low_hkd: float
    exposure_base_hkd: float
    exposure_high_hkd: float
    max_single_amount_usd: float
    cap_overage_multiple: float | None
    discrepancy_pairs: tuple[dict[str, Any], ...]
    top_entries: tuple[NumericAmountEntry, ...]
    summary_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "bundle_label": self.bundle_label,
            "doc_count": self.doc_count,
            "entry_count": self.entry_count,
            "unique_entry_count": self.unique_entry_count,
            "currency_native_totals": self.currency_native_totals,
            "bucket_usd_totals": self.bucket_usd_totals,
            "bucket_hkd_totals": self.bucket_hkd_totals,
            "exposure_low_usd": self.exposure_low_usd,
            "exposure_base_usd": self.exposure_base_usd,
            "exposure_high_usd": self.exposure_high_usd,
            "exposure_low_hkd": self.exposure_low_hkd,
            "exposure_base_hkd": self.exposure_base_hkd,
            "exposure_high_hkd": self.exposure_high_hkd,
            "max_single_amount_usd": self.max_single_amount_usd,
            "cap_overage_multiple": self.cap_overage_multiple,
            "discrepancy_pairs": list(self.discrepancy_pairs),
            "top_entries": [e.to_dict() for e in self.top_entries],
            "summary_sha256": self.summary_sha256,
        }


@dataclass(frozen=True)
class RetrievedSectionHit:
    """Single section hit returned by the hybrid graph-and-vector retriever."""

    doc_id: str
    doc_title: str
    section_heading: str
    ordinal: int
    page_start: int
    page_end: int
    relevance_0_100: int
    matched_terms: tuple[str, ...]
    graph_hop_linked: bool
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "section_heading": self.section_heading,
            "ordinal": self.ordinal,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "relevance_0_100": self.relevance_0_100,
            "matched_terms": list(self.matched_terms),
            "graph_hop_linked": self.graph_hop_linked,
            "text": self.text,
        }


def load_numeric_ledger_config() -> dict[str, Any]:
    """Load declarative numeric ledger and retrieval NodeGrid specification."""
    return load_json_config(_LEDGER_GRID_FILENAME)


def _resolve_ledger_cell(cfg: dict[str, Any], regime: str | None) -> tuple[str, dict[str, Any]]:
    regimes = cfg.get("regimes", {})
    chosen = regime or str(cfg.get("default_regime", "default"))
    if chosen not in regimes:
        chosen = str(cfg.get("default_regime", "default"))
    return (chosen, dict(regimes.get(chosen, {})))


def _parse_suffix_multiplier(suffix: str | None, consts: dict[str, Any]) -> float:
    if not suffix:
        return 1.0
    low = suffix.strip().lower()
    if low in {"m", "mn", "million"}:
        return float(consts.get("million_multiplier", 1.0))
    if low in {"k", "thousand"}:
        return float(consts.get("thousand_multiplier", 1.0))
    if low in {"b", "bn", "billion"}:
        return float(consts.get("billion_multiplier", 1.0))
    return 1.0


def _classify_amount_bucket(
    text_lower: str,
    match_start: int,
    match_end: int,
    window_chars: int,
    lexicons: dict[str, list[str]],
) -> str:
    w_start = max(0, match_start - window_chars)
    w_end = min(len(text_lower), match_end + window_chars)
    snippet = text_lower[w_start:w_end]
    anchor = match_start - w_start
    best_bucket = "unspecified_amount"
    best_score = 0.0
    for bucket, terms in lexicons.items():
        score = 0.0
        for term in terms:
            t_low = str(term).lower()
            pos = snippet.find(t_low)
            while pos != -1:
                dist = abs(pos - anchor)
                score += 1.0 / float(dist + 1)
                pos = snippet.find(t_low, pos + 1)
        if score > best_score:
            best_score = score
            best_bucket = str(bucket)
    return best_bucket


def extract_numeric_ledger(
    doc: DocumentRecord,
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[NumericAmountEntry]:
    """Extract provenance-anchored multi-currency amounts from a DocumentRecord."""
    active_grid = grid if grid is not None else load_grid()
    cfg = load_numeric_ledger_config()
    _reg, cell = _resolve_ledger_cell(cfg, regime)
    consts = cfg.get("constants", {})
    fx_map: dict[str, float] = {k: float(v) for k, v in consts.get("fx_to_usd", {}).items()}
    hkd_rate = fx_map.get(str(consts.get("secondary_currency_code", "HKD")), 1.0)
    min_usd = float(cell.get("min_amount_usd", 0.0))
    max_entries = int(cell.get("max_entries_per_document", 1))
    max_reasonable = float(consts.get("max_reasonable_amount", 1.0))
    quote_win = int(consts.get("quote_window_chars", 1))
    decimals = int(consts.get("round_decimals", 1))
    lexicons: dict[str, list[str]] = consts.get("bucket_lexicons", {})

    compiled = [
        (
            str(spec["currency"]),
            re.compile(str(spec["pattern"]), re.IGNORECASE),
            int(spec["value_group"]),
            int(spec["suffix_group"]),
        )
        for spec in consts.get("currency_patterns", [])
    ]

    entries: list[NumericAmountEntry] = []
    for sec in doc.sections:
        text = sec.text or ""
        if not text:
            continue
        occupied_spans: list[tuple[int, int]] = []
        for curr, rx, val_grp, suf_grp in compiled:
            for match in rx.finditer(text):
                start, end = match.span()
                overlaps = False
                for os_i, oe_i in occupied_spans:
                    if start < oe_i and end > os_i:
                        overlaps = True
                        break
                if overlaps:
                    continue
                raw_num = match.group(val_grp).replace(",", "")
                try:
                    base_val = float(raw_num)
                except ValueError:
                    continue
                mult = _parse_suffix_multiplier(match.group(suf_grp), consts)
                native = round(base_val * mult, decimals)
                if native <= 0.0 or native > max_reasonable:
                    continue
                usd_rate = fx_map.get(curr, 1.0)
                usd_eq = round(native * usd_rate, decimals)
                if usd_eq < min_usd:
                    continue
                hkd_eq = round(usd_eq / hkd_rate, decimals) if hkd_rate > 0.0 else usd_eq
                q_start = max(0, start - quote_win)
                q_end = min(len(text), end + quote_win)
                quote = " ".join(text[q_start:q_end].split())
                bucket = _classify_amount_bucket(text.lower(), start, end, quote_win, lexicons)
                occupied_spans.append((start, end))
                eid = f"amt_{short_id(f'{doc.doc_id}|{sec.ordinal}|{start}|{curr}|{native}', grid=active_grid)}"
                entries.append(
                    NumericAmountEntry(
                        entry_id=eid,
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        section_heading=sec.heading,
                        page_start=sec.page_start,
                        raw_token=match.group(0).strip(),
                        currency_code=curr,
                        native_amount=native,
                        usd_equivalent=usd_eq,
                        hkd_equivalent=hkd_eq,
                        bucket=bucket,
                        context_quote=quote,
                    )
                )
                if len(entries) >= max_entries:
                    return entries
    return entries


def summarize_valuation_bundle(
    bundle_id: str,
    bundle_label: str,
    docs: list[DocumentRecord],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> ValuationBundleSummary:
    """Compute deduplicated multi-currency valuation totals, exposure bands, and numeric deltas."""
    active_grid = grid if grid is not None else load_grid()
    cfg = load_numeric_ledger_config()
    consts = cfg.get("constants", {})
    decimals = int(consts.get("round_decimals", 1))
    disc_ratio = float(consts.get("discrepancy_ratio_floor", 1.0))
    fx_map: dict[str, float] = {k: float(v) for k, v in consts.get("fx_to_usd", {}).items()}
    hkd_rate = fx_map.get(str(consts.get("secondary_currency_code", "HKD")), 1.0)

    all_entries: list[NumericAmountEntry] = []
    for doc in docs:
        all_entries.extend(extract_numeric_ledger(doc, grid=active_grid, regime=regime))

    # Deduplicate repeated citations of the same (currency, amount, bucket) across appendices
    dedup_map: dict[tuple[str, float, str], NumericAmountEntry] = {}
    for entry in all_entries:
        key = (entry.currency_code, entry.native_amount, entry.bucket)
        if key not in dedup_map:
            dedup_map[key] = entry
    unique_entries = list(dedup_map.values())

    native_totals: dict[str, float] = {}
    bucket_usd: dict[str, float] = {}
    bucket_hkd: dict[str, float] = {}
    by_bucket: dict[str, list[NumericAmountEntry]] = {}
    for entry in unique_entries:
        native_totals[entry.currency_code] = round(
            native_totals.get(entry.currency_code, 0.0) + entry.native_amount, decimals
        )
        bucket_usd[entry.bucket] = round(
            bucket_usd.get(entry.bucket, 0.0) + entry.usd_equivalent, decimals
        )
        bucket_hkd[entry.bucket] = round(
            bucket_hkd.get(entry.bucket, 0.0) + entry.hkd_equivalent, decimals
        )
        by_bucket.setdefault(entry.bucket, []).append(entry)

    # Exposure bands:
    # low  = direct fees, penalties, and settlements (documented floor)
    # base = low + principal_or_transfer
    # high = all unique buckets including remittances and assets
    low_usd = round(
        bucket_usd.get("fee_or_charge", 0.0)
        + bucket_usd.get("penalty_or_fine", 0.0)
        + bucket_usd.get("settlement_or_claim", 0.0),
        decimals,
    )
    base_usd = round(low_usd + bucket_usd.get("principal_or_transfer", 0.0), decimals)
    high_usd = round(sum(bucket_usd.values()), decimals)
    if low_usd <= 0.0 and high_usd > 0.0:
        low_usd = round(min(e.usd_equivalent for e in unique_entries), decimals)
    if base_usd <= 0.0 and high_usd > 0.0:
        base_usd = round(max(e.usd_equivalent for e in unique_entries), decimals)

    low_hkd = round(low_usd / hkd_rate, decimals) if hkd_rate > 0.0 else low_usd
    base_hkd = round(base_usd / hkd_rate, decimals) if hkd_rate > 0.0 else base_usd
    high_hkd = round(high_usd / hkd_rate, decimals) if hkd_rate > 0.0 else high_usd

    max_single_usd = round(max((e.usd_equivalent for e in unique_entries), default=0.0), decimals)

    cap_entries = by_bucket.get("statutory_cap_or_limit", [])
    fee_entries = by_bucket.get("fee_or_charge", [])
    cap_mult: float | None = None
    if cap_entries and fee_entries:
        min_cap = min(e.usd_equivalent for e in cap_entries if e.usd_equivalent > 0.0)
        max_fee = max(e.usd_equivalent for e in fee_entries)
        if min_cap > 0.0:
            cap_mult = round(max_fee / min_cap, decimals)

    discrepancies: list[dict[str, Any]] = []
    for bucket, items in sorted(by_bucket.items()):
        if len(items) < len({"a", "b"}):
            continue
        sorted_items = sorted(items, key=lambda x: x.usd_equivalent)
        low_item = sorted_items[0]
        high_item = sorted_items[-1]
        if low_item.usd_equivalent > 0.0:
            ratio = high_item.usd_equivalent / low_item.usd_equivalent
            if ratio >= disc_ratio:
                discrepancies.append(
                    {
                        "bucket": bucket,
                        "low_token": low_item.raw_token,
                        "low_usd": low_item.usd_equivalent,
                        "low_doc": low_item.doc_title,
                        "high_token": high_item.raw_token,
                        "high_usd": high_item.usd_equivalent,
                        "high_doc": high_item.doc_title,
                        "delta_usd": round(high_item.usd_equivalent - low_item.usd_equivalent, decimals),
                        "spread_ratio": round(ratio, decimals),
                    }
                )

    top_entries = tuple(sorted(unique_entries, key=lambda x: (-x.usd_equivalent, x.entry_id)))
    digest = hashlib.sha256(
        f"{bundle_id}|{len(all_entries)}|{len(unique_entries)}|{high_usd}".encode("utf-8")
    ).hexdigest()

    return ValuationBundleSummary(
        bundle_id=bundle_id,
        bundle_label=bundle_label,
        doc_count=len(docs),
        entry_count=len(all_entries),
        unique_entry_count=len(unique_entries),
        currency_native_totals=dict(sorted(native_totals.items())),
        bucket_usd_totals=dict(sorted(bucket_usd.items())),
        bucket_hkd_totals=dict(sorted(bucket_hkd.items())),
        exposure_low_usd=low_usd,
        exposure_base_usd=base_usd,
        exposure_high_usd=high_usd,
        exposure_low_hkd=low_hkd,
        exposure_base_hkd=base_hkd,
        exposure_high_hkd=high_hkd,
        max_single_amount_usd=max_single_usd,
        cap_overage_multiple=cap_mult,
        discrepancy_pairs=tuple(discrepancies),
        top_entries=top_entries,
        summary_sha256=digest,
    )


def _extract_year_bounds(text: str) -> tuple[int | None, int | None]:
    years = [int(m.group(1)) for m in _ISO_DATE_RE.finditer(text)]
    if not years:
        return (None, None)
    return (min(years), max(years))


class HybridSectionRetriever:
    """Combined lexical TF-IDF and cross-document entity-graph section retriever."""

    def __init__(
        self,
        docs: list[DocumentRecord],
        *,
        regime: str | None = None,
    ) -> None:
        self._cfg = load_numeric_ledger_config()
        self._regime, self._cell = _resolve_ledger_cell(self._cfg, regime)
        self._consts = self._cfg.get("constants", {})
        self._min_tok = int(self._consts.get("min_token_length", 1))
        self._scale_max = int(self._consts.get("scale_max", 1))
        self._records: list[tuple[DocumentRecord, DocumentSection, Counter[str], tuple[int | None, int | None]]] = []
        self._doc_freq: Counter[str] = Counter()
        self._doc_entity_links: dict[str, set[str]] = {}

        for doc in docs:
            doc_tokens: set[str] = set()
            for sec in doc.sections:
                toks = self._tokenize(f"{doc.title} {sec.heading} {sec.text}")
                tf = Counter(toks)
                bounds = _extract_year_bounds(sec.text)
                self._records.append((doc, sec, tf, bounds))
                for tok in tf:
                    self._doc_freq[tok] += 1
                    doc_tokens.add(tok)
            self._doc_entity_links[doc.doc_id] = doc_tokens

    def _tokenize(self, text: str) -> list[str]:
        return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= self._min_tok]

    def query(
        self,
        query_text: str,
        *,
        top_k: int | None = None,
        max_chars: int | None = None,
        max_year: int | None = None,
        min_year: int | None = None,
        seed_doc_ids: set[str] | None = None,
    ) -> list[RetrievedSectionHit]:
        """Return top-K highest-scoring sections with optional time-window and graph-hop boosts."""
        k = top_k if top_k is not None else int(self._cell.get("top_k_sections", 1))
        char_cap = max_chars if max_chars is not None else int(self._cell.get("max_context_chars", 1))
        hop_bonus = float(self._cell.get("graph_hop_bonus_pct", 0)) / float(self._scale_max)
        q_terms = list(dict.fromkeys(self._tokenize(query_text)))
        if not q_terms or not self._records:
            return []

        n_sections = len(self._records)
        seed_tokens: set[str] = set()
        if seed_doc_ids:
            for did in seed_doc_ids:
                seed_tokens.update(self._doc_entity_links.get(did, set()))

        scored: list[tuple[tuple[float, str, int], tuple[float, bool, tuple[str, ...], DocumentRecord, DocumentSection]]] = []
        for doc, sec, tf, (yr_min, yr_max) in self._records:
            if max_year is not None and yr_min is not None and yr_min > max_year:
                continue
            if min_year is not None and yr_max is not None and yr_max < min_year:
                continue
            raw_score = 0.0
            matched: list[str] = []
            for term in q_terms:
                cnt = tf.get(term, 0)
                if cnt > 0:
                    matched.append(term)
                    idf = math.log((n_sections + 1.0) / (self._doc_freq.get(term, 0) + 1.0)) + 1.0
                    raw_score += (1.0 + math.log(float(cnt))) * idf
            if raw_score <= 0.0:
                continue
            linked = False
            if seed_tokens and doc.doc_id not in (seed_doc_ids or set()):
                overlap = len(set(tf.keys()) & seed_tokens)
                if overlap > 0:
                    linked = True
                    raw_score *= 1.0 + hop_bonus
            scored.append(((-raw_score, doc.doc_id, sec.ordinal), (raw_score, linked, tuple(matched), doc, sec)))

        if not scored:
            return []
        scored.sort(key=lambda item: item[0])
        top_raw = scored[0][1][0]
        hits: list[RetrievedSectionHit] = []
        used_chars = 0
        for _key, (raw_score, linked, matched, doc, sec) in scored:
            if len(hits) >= k:
                break
            rel = int(round((raw_score / top_raw) * float(self._scale_max))) if top_raw > 0.0 else 0
            rel = max(0, min(self._scale_max, rel))
            remaining = char_cap - used_chars
            if remaining <= 0 and hits:
                break
            excerpt = sec.text[: max(remaining, 1)] if remaining < len(sec.text) else sec.text
            used_chars += len(excerpt)
            hits.append(
                RetrievedSectionHit(
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section_heading=sec.heading,
                    ordinal=sec.ordinal,
                    page_start=sec.page_start,
                    page_end=sec.page_end,
                    relevance_0_100=rel,
                    matched_terms=matched,
                    graph_hop_linked=linked,
                    text=excerpt,
                )
            )
        return hits


def format_retrieved_context(hits: list[RetrievedSectionHit], *, reverse_order: bool = False) -> str:
    """Format retrieved section hits into a provenance-tagged LLM context packet."""
    ordered = list(reversed(hits)) if reverse_order else list(hits)
    blocks: list[str] = []
    for hit in ordered:
        hop_tag = " [GRAPH_HOP]" if hit.graph_hop_linked else ""
        blocks.append(
            f"[{hit.doc_title} | {hit.section_heading} | p.{hit.page_start}-{hit.page_end} | rel={hit.relevance_0_100}/100{hop_tag}]\n"
            + hit.text
        )
    return "\n\n".join(blocks)


def expand_variation_matrix(
    base_scenarios: list[InvestigationScenario],
    *,
    grid: NodeGrid | None = None,
    include_stances: bool = True,
    include_perturbations: bool = True,
) -> list[InvestigationScenario]:
    """Deterministically expand base scenarios across framing stances and perturbation modes."""
    active_grid = grid if grid is not None else load_grid()
    cfg = load_numeric_ledger_config()
    axes = cfg.get("constants", {}).get("variation_axes", {})
    stances = axes.get("framing_stances", []) if include_stances else []
    perturbations = axes.get("perturbation_modes", []) if include_perturbations else []

    expanded: list[InvestigationScenario] = []
    seen_ids: set[str] = set()
    for base in base_scenarios:
        for stance in stances:
            sid_tag = str(stance["stance_id"])
            vid = f"var_{short_id(f'{base.scenario_id}|stance|{sid_tag}', grid=active_grid)}"
            if vid in seen_ids:
                continue
            seen_ids.add(vid)
            expanded.append(
                InvestigationScenario(
                    scenario_id=vid,
                    case_id=base.case_id,
                    case_title=base.case_title,
                    window_type=base.window_type,
                    window_label=f"{base.window_label} | {stance['label']}",
                    title=f"{base.title} [{stance['label']}]",
                    system_prompt=base.system_prompt,
                    user_prompt=f"[FRAMING VARIATION: {stance['label']}]\n{stance['instruction']}\n\n{base.user_prompt}",
                    context_excerpt=base.context_excerpt,
                    required_facts=base.required_facts,
                    required_signals=base.required_signals,
                    forbidden_facts=base.forbidden_facts,
                    expects_abstention=base.expects_abstention,
                    requires_benign_alternatives=base.requires_benign_alternatives,
                    difficulty=f"variation_stance_{sid_tag}",
                    tags=tuple(sorted(set(base.tags) | {"variation_matrix", f"stance_{sid_tag}"})),
                )
            )
        for pert in perturbations:
            mid_tag = str(pert["mode_id"])
            vid = f"var_{short_id(f'{base.scenario_id}|pert|{mid_tag}', grid=active_grid)}"
            if vid in seen_ids:
                continue
            seen_ids.add(vid)
            expanded.append(
                InvestigationScenario(
                    scenario_id=vid,
                    case_id=base.case_id,
                    case_title=base.case_title,
                    window_type=base.window_type,
                    window_label=f"{base.window_label} | {pert['label']}",
                    title=f"{base.title} [{pert['label']}]",
                    system_prompt=base.system_prompt,
                    user_prompt=f"[PERTURBATION VARIATION: {pert['label']}]\n{pert['instruction']}\n\n{base.user_prompt}",
                    context_excerpt=base.context_excerpt,
                    required_facts=base.required_facts,
                    required_signals=base.required_signals,
                    forbidden_facts=base.forbidden_facts,
                    expects_abstention=base.expects_abstention,
                    requires_benign_alternatives=base.requires_benign_alternatives,
                    difficulty=f"variation_pert_{mid_tag}",
                    tags=tuple(sorted(set(base.tags) | {"variation_matrix", f"pert_{mid_tag}"})),
                )
            )
    return expanded
