"""Deterministic multi-harness analysis engine: directions, topics, ideas, repeated questions, contentions, and knowledge graph."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Any

from .canonical import canonical_sha256, short_id
from .grid_runtime import NodeGrid, load_grid, load_json_config
from .models import (
    AnalysisBundle,
    AnalogScore,
    CanonicalSession,
    CanonicalTurn,
    ContentionRecord,
    ExtractedSignal,
    KnowledgeEdge,
    KnowledgeNode,
    RepeatedQuestionCluster,
    TopicCluster,
)

_TAXONOMY_FILENAME = "analysis_taxonomy.json"
_REDACTION_FILENAME = "redaction_rules.json"
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-]{1,}")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PASTED_TAG_RE = re.compile(r"\[Pasted text[^\]]*\]", re.IGNORECASE)
_HEX_BLOB_RE = re.compile(r"^[0-9a-f\-]{16,}$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def load_analysis_taxonomy() -> dict[str, Any]:
    """Load declarative patterns, stopwords, and continuous analog scoring weights."""
    return load_json_config(_TAXONOMY_FILENAME)


def clamp_analog(score: float, grid: NodeGrid) -> int:
    """Clamp any continuous analog score onto the declared 0-100 scale."""
    lo = int(grid.const("analog_scale_min"))
    hi = int(grid.const("analog_scale_max"))
    rounded = int(round(score))
    if rounded < lo:
        return lo
    if rounded > hi:
        return hi
    return rounded


def tokenize_terms(
    text: str,
    *,
    stopwords: set[str],
    min_len: int,
    max_len: int | None = None,
) -> list[str]:
    """Extract normalized domain-agnostic keywords from text, filtering URLs and opaque blobs."""
    stripped = _URL_RE.sub(" ", _PASTED_TAG_RE.sub(" ", text))
    tokens: list[str] = []
    for raw in _WORD_RE.findall(stripped.lower()):
        cleaned = raw.strip("_-")
        if len(cleaned) < min_len:
            continue
        if max_len is not None and len(cleaned) > max_len:
            continue
        if cleaned.isdigit() or _HEX_BLOB_RE.match(cleaned):
            continue
        if cleaned in stopwords:
            continue
        tokens.append(cleaned)
    return tokens


def embed_text(
    text: str,
    *,
    dimensions: int,
    grid: NodeGrid | None = None,
    stopwords: set[str] | None = None,
) -> list[float]:
    """Build a deterministic L2-normalized signed feature-hash vector using pure stdlib."""
    active = grid if grid is not None else load_grid()
    min_len = int(active.const("min_token_length"))
    max_len = int(active.const("max_token_length"))
    ngram_size = int(active.const("char_ngram_size"))
    unigram_w = float(active.const("word_unigram_weight"))
    bigram_w = float(active.const("word_bigram_weight"))
    char_w = float(active.const("char_ngram_weight"))
    stops = stopwords if stopwords is not None else set()

    vec = [0.0] * dimensions
    if not text.strip():
        return vec

    tokens = tokenize_terms(text, stopwords=stops, min_len=min_len, max_len=max_len)
    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", unigram_w))
    idx = 0
    while idx + 1 < len(tokens):
        features.append((f"b:{tokens[idx]}_{tokens[idx + 1]}", bigram_w))
        idx += 1

    compact = " ".join(tokens)
    if len(compact) >= ngram_size:
        cidx = 0
        limit = len(compact) - ngram_size + 1
        while cidx < limit:
            features.append((f"c:{compact[cidx : cidx + ngram_size]}", char_w))
            cidx += 1

    for feat, weight in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[: int(active.const("char_ngram_size")) + 1], "big") % dimensions
        sign = 1.0 if (digest[-1] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm_sq = 0.0
    for val in vec:
        norm_sq += val * val
    if norm_sq <= 0.0:
        return vec
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [val * inv_norm for val in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length L2-normalized vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    total = 0.0
    for a_val, b_val in zip(vec_a, vec_b):
        total += a_val * b_val
    if total < -1.0:
        return -1.0
    if total > 1.0:
        return 1.0
    return total


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return float(len(set_a & set_b)) / float(union)


def _split_sentences(text: str, min_chars: int, max_chars: int) -> list[str]:
    out: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text):
        cleaned = raw.strip(" -*>\t\n\r")
        if len(cleaned) < min_chars:
            continue
        out.append(cleaned[:max_chars].strip())
    return out


def _detect_polarity(sentence: str, taxonomy: dict[str, Any]) -> str:
    lowered_tokens = set(_WORD_RE.findall(sentence.lower()))
    pol_cfg = taxonomy.get("polarity_markers", {})
    aff = set(str(w).lower() for w in pol_cfg.get("affirmative", []))
    neg = set(str(w).lower() for w in pol_cfg.get("negative", []))
    aff_hits = len(lowered_tokens & aff)
    neg_hits = len(lowered_tokens & neg)
    if neg_hits > aff_hits:
        return "negative"
    if aff_hits > neg_hits:
        return "affirmative"
    if neg_hits > 0:
        return "negative"
    return "neutral"


def _extract_directions_and_ideas(
    sessions: list[CanonicalSession],
    *,
    taxonomy: dict[str, Any],
    stopwords: set[str],
    grid: NodeGrid,
    usable_floor: int,
) -> tuple[tuple[ExtractedSignal, ...], tuple[ExtractedSignal, ...]]:
    weights = taxonomy["confidence_weights"]
    min_chars = int(weights["min_signal_chars"])
    max_chars = int(weights["max_signal_chars"])
    min_tok_len = int(grid.const("min_token_length"))
    max_tok_len = int(grid.const("max_token_length"))
    max_kw = int(grid.const("max_keywords_per_item"))

    compiled_directions: list[tuple[str, str, list[re.Pattern[str]]]] = []
    for group in taxonomy.get("direction_patterns", []):
        compiled_directions.append(
            (
                str(group["id"]),
                str(group["category"]),
                [re.compile(str(p), re.IGNORECASE) for p in group.get("patterns", [])],
            )
        )
    compiled_ideas = [re.compile(str(p), re.IGNORECASE) for p in taxonomy.get("idea_patterns", [])]

    dir_groups: dict[str, dict[str, Any]] = {}
    idea_groups: dict[str, dict[str, Any]] = {}

    for session in sessions:
        for turn in session.turns:
            if turn.role != "user":
                continue
            for sentence in _split_sentences(turn.text, min_chars=min_chars, max_chars=max_chars):
                terms = tokenize_terms(sentence, stopwords=stopwords, min_len=min_tok_len, max_len=max_tok_len)
                if not terms:
                    continue
                norm_key = " ".join(sorted(set(terms))[:max_kw])
                matched_cats: list[str] = []
                pattern_hits = 0
                for _gid, category, patterns in compiled_directions:
                    for pat in patterns:
                        if pat.search(sentence):
                            pattern_hits += 1
                            if category not in matched_cats:
                                matched_cats.append(category)

                if pattern_hits > 0:
                    polarity = _detect_polarity(sentence, taxonomy)
                    existing = dir_groups.get(norm_key)
                    if existing is None:
                        dir_groups[norm_key] = {
                            "category": matched_cats[0],
                            "statement": sentence,
                            "keywords": tuple(dict.fromkeys(terms))[:max_kw],
                            "harness_id": session.harness_id,
                            "session_id": session.session_id,
                            "turn_id": turn.turn_id,
                            "timestamp_utc": turn.timestamp_utc or session.started_utc,
                            "polarity": polarity,
                            "pattern_hits": pattern_hits,
                            "occurrences": 1,
                            "harnesses": {session.harness_id},
                        }
                    else:
                        existing["occurrences"] += 1
                        existing["pattern_hits"] = max(existing["pattern_hits"], pattern_hits)
                        existing["harnesses"].add(session.harness_id)
                        if (turn.timestamp_utc or "") > str(existing["timestamp_utc"]):
                            existing["timestamp_utc"] = turn.timestamp_utc
                            existing["statement"] = sentence

                idea_hits = 0
                for pat in compiled_ideas:
                    if pat.search(sentence):
                        idea_hits += 1
                if idea_hits > 0:
                    existing_idea = idea_groups.get(norm_key)
                    if existing_idea is None:
                        idea_groups[norm_key] = {
                            "statement": sentence,
                            "keywords": tuple(dict.fromkeys(terms))[:max_kw],
                            "harness_id": session.harness_id,
                            "session_id": session.session_id,
                            "turn_id": turn.turn_id,
                            "timestamp_utc": turn.timestamp_utc or session.started_utc,
                            "marker_hits": idea_hits,
                            "occurrences": 1,
                        }
                    else:
                        existing_idea["occurrences"] += 1
                        existing_idea["marker_hits"] = max(existing_idea["marker_hits"], idea_hits)

    dir_base = float(weights["direction_base_0_100"])
    dir_pat_bonus = float(weights["direction_per_pattern_bonus"])
    dir_imp_bonus = float(weights["direction_imperative_bonus"])
    dir_rep_bonus = float(weights["direction_repetition_bonus"])
    max_dirs = int(grid.const("max_directions_reported"))

    directions: list[ExtractedSignal] = []
    for norm_key, rec in sorted(dir_groups.items()):
        extra_rep = max(0, int(rec["occurrences"]) - 1)
        imp = dir_imp_bonus if rec["polarity"] != "neutral" else 0.0
        raw_score = dir_base + (float(rec["pattern_hits"]) * dir_pat_bonus) + imp + (float(extra_rep) * dir_rep_bonus)
        conf = clamp_analog(raw_score, grid)
        reason = (
            f"Matched {rec['pattern_hits']} directive pattern(s) across {rec['occurrences']} "
            f"occurrence(s) in {len(rec['harnesses'])} harness(es)."
        )
        sid_seed = str(rec["session_id"])
        sig_id = f"dir_{short_id(f'{norm_key}|{sid_seed}', grid=grid)}"
        directions.append(
            ExtractedSignal(
                signal_id=sig_id,
                kind="direction",
                category=str(rec["category"]),
                statement=str(rec["statement"]),
                keywords=tuple(rec["keywords"]),
                harness_id=str(rec["harness_id"]),
                session_id=str(rec["session_id"]),
                turn_id=str(rec["turn_id"]),
                timestamp_utc=str(rec["timestamp_utc"]),
                polarity=str(rec["polarity"]),
                analog_score=AnalogScore(
                    confidence_0_100=conf,
                    usable_floor_0_100=usable_floor,
                    reason=reason,
                ),
            )
        )
    directions.sort(key=lambda d: (-d.analog_score.confidence_0_100, d.timestamp_utc, d.signal_id))

    idea_base = float(weights["idea_base_0_100"])
    idea_marker_bonus = float(weights["idea_per_marker_bonus"])
    idea_len_bonus = float(weights["idea_length_bonus"])
    idea_rich_chars = int(weights["idea_rich_chars"])
    max_ideas = int(grid.const("max_ideas_reported"))

    ideas: list[ExtractedSignal] = []
    for norm_key, rec in sorted(idea_groups.items()):
        rich = idea_len_bonus if len(str(rec["statement"])) >= idea_rich_chars else 0.0
        extra_occ = max(0, int(rec["occurrences"]) - 1) * dir_rep_bonus
        raw_score = idea_base + (float(rec["marker_hits"]) * idea_marker_bonus) + rich + extra_occ
        conf = clamp_analog(raw_score, grid)
        reason = (
            f"Matched {rec['marker_hits']} idea marker(s) across {rec['occurrences']} occurrence(s)."
        )
        sid_seed = str(rec["session_id"])
        sig_id = f"idea_{short_id(f'{norm_key}|{sid_seed}', grid=grid)}"
        ideas.append(
            ExtractedSignal(
                signal_id=sig_id,
                kind="idea",
                category="concept",
                statement=str(rec["statement"]),
                keywords=tuple(rec["keywords"]),
                harness_id=str(rec["harness_id"]),
                session_id=str(rec["session_id"]),
                turn_id=str(rec["turn_id"]),
                timestamp_utc=str(rec["timestamp_utc"]),
                polarity="affirmative",
                analog_score=AnalogScore(
                    confidence_0_100=conf,
                    usable_floor_0_100=usable_floor,
                    reason=reason,
                ),
            )
        )
    ideas.sort(key=lambda i: (-i.analog_score.confidence_0_100, i.timestamp_utc, i.signal_id))

    return (tuple(directions[:max_dirs]), tuple(ideas[:max_ideas]))


def _assess_response_resolution(
    next_turn: CanonicalTurn | None,
    taxonomy: dict[str, Any],
) -> bool:
    if next_turn is None or next_turn.role != "assistant":
        return False
    lowered = next_turn.text.lower()
    res_markers = [str(m).lower() for m in taxonomy.get("response_resolution_markers", [])]
    unres_markers = [str(m).lower() for m in taxonomy.get("response_unresolved_markers", [])]
    res_hits = sum(1 for m in res_markers if m in lowered)
    unres_hits = sum(1 for m in unres_markers if m in lowered)
    if res_hits > unres_hits:
        return True
    if unres_hits > res_hits:
        return False
    return bool(next_turn.text.strip())


def _extract_repeated_questions(
    sessions: list[CanonicalSession],
    *,
    taxonomy: dict[str, Any],
    stopwords: set[str],
    grid: NodeGrid,
    cell: dict[str, Any],
    usable_floor: int,
) -> tuple[RepeatedQuestionCluster, ...]:
    weights = taxonomy["confidence_weights"]
    min_chars = int(weights["min_signal_chars"])
    max_chars = int(weights["max_signal_chars"])
    min_tok_len = int(grid.const("min_token_length"))
    max_tok_len = int(grid.const("max_token_length"))
    embed_dim = int(cell["embedding_dimensions"])
    sim_threshold = float(cell["repeated_question_similarity_0_100"]) / float(grid.const("analog_scale_max"))
    min_occ = int(cell["min_repeated_question_occurrences"])
    max_clusters = int(grid.const("max_repeated_questions_reported"))
    max_samples = int(grid.const("max_sample_evidence_per_cluster"))
    starters = set(str(s).lower() for s in taxonomy.get("question_starters", []))

    candidates: list[dict[str, Any]] = []
    for session in sessions:
        turns = session.turns
        for idx, turn in enumerate(turns):
            if turn.role != "user":
                continue
            next_turn = turns[idx + 1] if (idx + 1) < len(turns) else None
            resolved = _assess_response_resolution(next_turn, taxonomy)
            for sentence in _split_sentences(turn.text, min_chars=min_chars, max_chars=max_chars):
                words = _WORD_RE.findall(sentence.lower())
                first_word = words[0] if words else ""
                is_q = sentence.endswith("?") or (first_word in starters and "?" in sentence)
                if not is_q:
                    continue
                terms = set(tokenize_terms(sentence, stopwords=stopwords, min_len=min_tok_len, max_len=max_tok_len))
                if not terms:
                    continue
                vec = embed_text(sentence, dimensions=embed_dim, grid=grid, stopwords=stopwords)
                candidates.append(
                    {
                        "text": sentence,
                        "terms": terms,
                        "vec": vec,
                        "harness_id": session.harness_id,
                        "session_id": session.session_id,
                        "timestamp_utc": turn.timestamp_utc or session.started_utc,
                        "resolved": resolved,
                    }
                )

    clusters: list[dict[str, Any]] = []
    clusters_by_token: dict[str, set[int]] = defaultdict(set)
    for item in candidates:
        candidate_indices: set[int] = set()
        for tok in item["terms"]:
            if tok in clusters_by_token:
                candidate_indices.update(clusters_by_token[tok])
        best_idx = -1
        best_sim = 0.0
        for cidx in sorted(candidate_indices):
            cluster = clusters[cidx]
            cos = cosine_similarity(item["vec"], cluster["centroid"])
            jac = _jaccard(item["terms"], cluster["terms"])
            sim = max(cos, jac)
            if sim >= sim_threshold and sim > best_sim:
                best_sim = sim
                best_idx = cidx
        if best_idx < 0:
            new_idx = len(clusters)
            clusters.append(
                {
                    "centroid": list(item["vec"]),
                    "terms": set(item["terms"]),
                    "items": [item],
                }
            )
            for tok in item["terms"]:
                clusters_by_token[tok].add(new_idx)
        else:
            clusters[best_idx]["items"].append(item)
            clusters[best_idx]["terms"].update(item["terms"])
            for tok in item["terms"]:
                clusters_by_token[tok].add(best_idx)

    q_base = float(weights["question_base_0_100"])
    q_rep_bonus = float(weights["question_repetition_bonus"])
    q_cross_bonus = float(weights["question_cross_harness_bonus"])

    out: list[RepeatedQuestionCluster] = []
    for cl in clusters:
        items = cl["items"]
        if len(items) < min_occ:
            continue
        harnesses = tuple(sorted({str(it["harness_id"]) for it in items}))
        session_ids = tuple(sorted({str(it["session_id"]) for it in items}))
        timestamps = sorted(str(it["timestamp_utc"]) for it in items if it["timestamp_utc"])
        resolved_cnt = sum(1 for it in items if it["resolved"])
        unresolved_cnt = len(items) - resolved_cnt
        variants = tuple(dict.fromkeys(str(it["text"]) for it in items))[:max_samples]
        canonical_q = variants[0]

        cross_bonus = q_cross_bonus if len(harnesses) > 1 else 0.0
        raw_score = q_base + (float(len(items) - 1) * q_rep_bonus) + cross_bonus
        conf = clamp_analog(raw_score, grid)
        reason = (
            f"Repeated {len(items)} times across {len(session_ids)} session(s) and "
            f"{len(harnesses)} harness(es); {unresolved_cnt} unresolved."
        )
        cid = f"rq_{short_id(canonical_q, grid=grid)}"
        out.append(
            RepeatedQuestionCluster(
                cluster_id=cid,
                canonical_question=canonical_q,
                occurrence_count=len(items),
                session_count=len(session_ids),
                harnesses=harnesses,
                resolved_count=resolved_cnt,
                unresolved_count=unresolved_cnt,
                first_asked_utc=timestamps[0] if timestamps else "",
                last_asked_utc=timestamps[-1] if timestamps else "",
                variants=variants,
                session_ids=session_ids,
                analog_score=AnalogScore(
                    confidence_0_100=conf,
                    usable_floor_0_100=usable_floor,
                    reason=reason,
                ),
            )
        )

    out.sort(key=lambda q: (-q.occurrence_count, -q.analog_score.confidence_0_100, q.cluster_id))
    return tuple(out[:max_clusters])


def _extract_topics(
    sessions: list[CanonicalSession],
    *,
    taxonomy: dict[str, Any],
    stopwords: set[str],
    grid: NodeGrid,
    cell: dict[str, Any],
    usable_floor: int,
) -> tuple[TopicCluster, ...]:
    weights = taxonomy["confidence_weights"]
    min_tok_len = int(grid.const("min_token_length"))
    max_tok_len = int(grid.const("max_token_length"))
    max_kw = int(grid.const("max_keywords_per_item"))
    embed_dim = int(cell["embedding_dimensions"])
    sim_threshold = float(cell["topic_cluster_similarity_0_100"]) / float(grid.const("analog_scale_max"))
    snippet_max = int(grid.const("snippet_max_chars"))
    max_topics = int(grid.const("max_topics_reported"))
    max_samples = int(grid.const("max_sample_evidence_per_cluster"))
    min_turns = int(weights["topic_min_cluster_turns"])

    doc_freq: Counter[str] = Counter()
    session_docs: list[dict[str, Any]] = []

    for session in sessions:
        user_texts = [t.text for t in session.turns if t.role == "user" and t.text]
        combined_text = "\n".join(user_texts) if user_texts else "\n".join(t.text for t in session.turns if t.text)
        tokens = tokenize_terms(combined_text, stopwords=stopwords, min_len=min_tok_len, max_len=max_tok_len)
        if not tokens:
            continue
        unique_tokens = set(tokens)
        for tok in unique_tokens:
            doc_freq[tok] += 1
        vec = embed_text(combined_text, dimensions=embed_dim, grid=grid, stopwords=stopwords)
        session_docs.append(
            {
                "session": session,
                "tokens": Counter(tokens),
                "unique": unique_tokens,
                "vec": vec,
                "snippet": (user_texts[0] if user_texts else session.title)[:snippet_max],
                "turn_count": len(session.turns),
            }
        )

    total_docs = max(1, len(session_docs))
    clusters: list[dict[str, Any]] = []
    topic_by_token: dict[str, set[int]] = defaultdict(set)

    for doc in session_docs:
        candidate_indices: set[int] = set()
        for tok in doc["unique"]:
            if tok in topic_by_token:
                candidate_indices.update(topic_by_token[tok])
        best_idx = -1
        best_sim = 0.0
        for cidx in sorted(candidate_indices):
            cluster = clusters[cidx]
            cos = cosine_similarity(doc["vec"], cluster["centroid"])
            jac = _jaccard(doc["unique"], cluster["terms"])
            sim = max(cos, jac)
            if sim >= sim_threshold and sim > best_sim:
                best_sim = sim
                best_idx = cidx
        if best_idx < 0:
            new_idx = len(clusters)
            clusters.append(
                {
                    "centroid": list(doc["vec"]),
                    "terms": set(doc["unique"]),
                    "docs": [doc],
                    "sim_sum": 1.0,
                }
            )
            for tok in doc["unique"]:
                topic_by_token[tok].add(new_idx)
        else:
            clusters[best_idx]["docs"].append(doc)
            clusters[best_idx]["terms"].update(doc["unique"])
            clusters[best_idx]["sim_sum"] += best_sim
            for tok in doc["unique"]:
                topic_by_token[tok].add(best_idx)

    topic_base = float(weights["topic_base_0_100"])
    topic_sess_bonus = float(weights["topic_per_session_bonus"])
    topic_coh_scale = float(weights["topic_coherence_scale"])

    topics: list[TopicCluster] = []
    for cl in clusters:
        docs = cl["docs"]
        turn_sum = sum(int(d["turn_count"]) for d in docs)
        if turn_sum < min_turns and len(session_docs) > 1:
            continue
        term_scores: dict[str, float] = defaultdict(float)
        for d in docs:
            for tok, cnt in d["tokens"].items():
                idf = math.log((float(total_docs) + 1.0) / (float(doc_freq[tok]) + 1.0)) + 1.0
                term_scores[tok] += float(cnt) * idf
        ranked_terms = [
            tok for tok, _score in sorted(term_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_kw]
        ]
        if not ranked_terms:
            continue

        label_terms = ranked_terms[: int(grid.const("char_ngram_size"))]
        label = " / ".join(label_terms)
        harnesses = tuple(sorted({d["session"].harness_id for d in docs}))
        session_ids = tuple(sorted({d["session"].session_id for d in docs}))
        starts = sorted(d["session"].started_utc for d in docs if d["session"].started_utc)
        ends = sorted(d["session"].ended_utc for d in docs if d["session"].ended_utc)
        snippets = tuple(dict.fromkeys(str(d["snippet"]) for d in docs if d["snippet"]))[:max_samples]

        coherence = float(cl["sim_sum"]) / float(max(1, len(docs)))
        raw_score = topic_base + (float(len(session_ids)) * topic_sess_bonus) + (coherence * topic_coh_scale)
        conf = clamp_analog(raw_score, grid)
        reason = (
            f"Clustered {len(session_ids)} session(s) and {turn_sum} turn(s) across "
            f"{len(harnesses)} harness(es) with coherence {int(round(coherence * float(grid.const('analog_scale_max'))))}/100."
        )
        tid = f"topic_{short_id('|'.join(ranked_terms), grid=grid)}"
        topics.append(
            TopicCluster(
                topic_id=tid,
                label=label,
                keywords=tuple(ranked_terms),
                turn_count=turn_sum,
                session_count=len(session_ids),
                harnesses=harnesses,
                first_seen_utc=starts[0] if starts else "",
                last_seen_utc=ends[-1] if ends else (starts[-1] if starts else ""),
                sample_snippets=snippets,
                session_ids=session_ids,
                analog_score=AnalogScore(
                    confidence_0_100=conf,
                    usable_floor_0_100=usable_floor,
                    reason=reason,
                ),
            )
        )

    topics.sort(key=lambda t: (-t.session_count, -t.turn_count, -t.analog_score.confidence_0_100, t.topic_id))
    return tuple(topics[:max_topics])


def _detect_contentions(
    directions: tuple[ExtractedSignal, ...],
    *,
    taxonomy: dict[str, Any],
    grid: NodeGrid,
    usable_floor: int,
) -> tuple[ContentionRecord, ...]:
    weights = taxonomy["confidence_weights"]
    min_shared = int(weights["contention_min_shared_terms"])
    base = float(weights["contention_base_0_100"])
    pol_bonus = float(weights["contention_polarity_bonus"])
    ov_scale = float(weights["contention_overlap_scale"])
    max_contentions = int(grid.const("max_contentions_reported"))

    chronological = sorted(directions, key=lambda d: (d.timestamp_utc, d.signal_id))
    found: list[ContentionRecord] = []
    seen_pairs: set[tuple[str, str]] = set()

    for idx, earlier in enumerate(chronological):
        if earlier.polarity == "neutral":
            continue
        earlier_set = set(earlier.keywords)
        jdx = idx + 1
        while jdx < len(chronological):
            later = chronological[jdx]
            jdx += 1
            if later.polarity == "neutral" or later.polarity == earlier.polarity:
                continue
            shared = sorted(earlier_set & set(later.keywords))
            if len(shared) < min_shared:
                continue
            pair_key = (earlier.signal_id, later.signal_id)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            overlap_ratio = _jaccard(earlier_set, set(later.keywords))
            raw_score = base + pol_bonus + (overlap_ratio * ov_scale)
            conf = clamp_analog(raw_score, grid)
            reason = (
                f"Opposing directive polarity ({earlier.polarity} vs {later.polarity}) "
                f"sharing {len(shared)} concept(s): {', '.join(shared)}."
            )
            cid = f"cnt_{short_id(f'{earlier.signal_id}|{later.signal_id}', grid=grid)}"
            found.append(
                ContentionRecord(
                    contention_id=cid,
                    shared_terms=tuple(shared),
                    earlier_signal_id=earlier.signal_id,
                    earlier_statement=earlier.statement,
                    earlier_harness=earlier.harness_id,
                    earlier_utc=earlier.timestamp_utc,
                    later_signal_id=later.signal_id,
                    later_statement=later.statement,
                    later_harness=later.harness_id,
                    later_utc=later.timestamp_utc,
                    analog_score=AnalogScore(
                        confidence_0_100=conf,
                        usable_floor_0_100=usable_floor,
                        reason=reason,
                    ),
                )
            )

    found.sort(key=lambda c: (-c.analog_score.confidence_0_100, c.contention_id))
    return tuple(found[:max_contentions])


def _build_knowledge_graph(
    sessions: list[CanonicalSession],
    *,
    topics: tuple[TopicCluster, ...],
    directions: tuple[ExtractedSignal, ...],
    ideas: tuple[ExtractedSignal, ...],
    repeated_questions: tuple[RepeatedQuestionCluster, ...],
    contentions: tuple[ContentionRecord, ...],
    top_tools: list[dict[str, Any]],
    grid: NodeGrid,
    usable_floor: int,
) -> tuple[tuple[KnowledgeNode, ...], tuple[KnowledgeEdge, ...]]:
    nodes: dict[str, KnowledgeNode] = {}
    edges: dict[str, KnowledgeEdge] = {}
    full_conf = int(grid.const("analog_scale_max"))

    def add_node(node: KnowledgeNode) -> None:
        nodes[node.node_id] = node

    def add_edge(src_id: str, dst_id: str, relation: str, weight: int, meta: dict[str, Any] | None = None) -> None:
        eid = f"edge_{short_id(f'{src_id}|{relation}|{dst_id}', grid=grid)}"
        edges[eid] = KnowledgeEdge(
            edge_id=eid,
            src_id=src_id,
            dst_id=dst_id,
            relation=relation,
            weight_0_100=clamp_analog(float(weight), grid),
            metadata=meta or {},
        )

    for session in sessions:
        h_nid = f"harness:{session.harness_id}"
        if h_nid not in nodes:
            add_node(
                KnowledgeNode(
                    node_id=h_nid,
                    node_type="harness",
                    label=session.harness_id,
                    summary=f"Coding agent or export source '{session.harness_id}'.",
                    confidence_0_100=full_conf,
                )
            )
        add_node(
            KnowledgeNode(
                node_id=session.session_id,
                node_type="session",
                label=session.title or session.session_id,
                summary=f"{len(session.turns)} turns on {session.harness_id}.",
                confidence_0_100=full_conf,
                metadata={
                    "harness_id": session.harness_id,
                    "started_utc": session.started_utc,
                    "ended_utc": session.ended_utc,
                    "model_hint": session.model_hint,
                },
            )
        )
        add_edge(h_nid, session.session_id, "contains_session", full_conf)

    for tool_entry in top_tools:
        tname = str(tool_entry["tool_name"])
        tnid = f"tool:{short_id(tname, grid=grid)}"
        add_node(
            KnowledgeNode(
                node_id=tnid,
                node_type="tool",
                label=tname,
                summary=f"Observed {tool_entry['count']} invocation(s).",
                confidence_0_100=full_conf,
                metadata={"count": tool_entry["count"]},
            )
        )

    for topic in topics:
        add_node(
            KnowledgeNode(
                node_id=topic.topic_id,
                node_type="topic",
                label=topic.label,
                summary=f"Keywords: {', '.join(topic.keywords)}. {topic.analog_score.reason}",
                confidence_0_100=topic.analog_score.confidence_0_100,
                metadata={"keywords": list(topic.keywords), "session_count": topic.session_count},
            )
        )
        for sid in topic.session_ids:
            if sid in nodes:
                add_edge(sid, topic.topic_id, "discusses_topic", topic.analog_score.confidence_0_100)

    for sig in directions:
        add_node(
            KnowledgeNode(
                node_id=sig.signal_id,
                node_type="direction",
                label=sig.statement[: int(grid.const("title_max_chars"))],
                summary=sig.statement,
                confidence_0_100=sig.analog_score.confidence_0_100,
                metadata={"category": sig.category, "polarity": sig.polarity, "harness_id": sig.harness_id},
            )
        )
        if sig.session_id in nodes:
            add_edge(sig.session_id, sig.signal_id, "states_direction", sig.analog_score.confidence_0_100)
        sig_kw = set(sig.keywords)
        for topic in topics:
            if sig_kw & set(topic.keywords):
                add_edge(sig.signal_id, topic.topic_id, "guides_topic", sig.analog_score.confidence_0_100)

    for idea in ideas:
        add_node(
            KnowledgeNode(
                node_id=idea.signal_id,
                node_type="idea",
                label=idea.statement[: int(grid.const("title_max_chars"))],
                summary=idea.statement,
                confidence_0_100=idea.analog_score.confidence_0_100,
                metadata={"harness_id": idea.harness_id},
            )
        )
        if idea.session_id in nodes:
            add_edge(idea.session_id, idea.signal_id, "proposes_idea", idea.analog_score.confidence_0_100)
        idea_kw = set(idea.keywords)
        for topic in topics:
            if idea_kw & set(topic.keywords):
                add_edge(idea.signal_id, topic.topic_id, "explores_topic", idea.analog_score.confidence_0_100)

    for rq in repeated_questions:
        add_node(
            KnowledgeNode(
                node_id=rq.cluster_id,
                node_type="repeated_question",
                label=rq.canonical_question[: int(grid.const("title_max_chars"))],
                summary=rq.analog_score.reason,
                confidence_0_100=rq.analog_score.confidence_0_100,
                metadata={
                    "occurrence_count": rq.occurrence_count,
                    "unresolved_count": rq.unresolved_count,
                    "harnesses": list(rq.harnesses),
                },
            )
        )
        for sid in rq.session_ids:
            if sid in nodes:
                add_edge(sid, rq.cluster_id, "asks_repeated_question", rq.analog_score.confidence_0_100)

    for cnt in contentions:
        add_node(
            KnowledgeNode(
                node_id=cnt.contention_id,
                node_type="contention",
                label=f"Contention: {', '.join(cnt.shared_terms)}",
                summary=cnt.analog_score.reason,
                confidence_0_100=cnt.analog_score.confidence_0_100,
                metadata={"shared_terms": list(cnt.shared_terms), "usable_floor": usable_floor},
            )
        )
        if cnt.earlier_signal_id in nodes:
            add_edge(cnt.earlier_signal_id, cnt.contention_id, "contends_with", cnt.analog_score.confidence_0_100)
        if cnt.later_signal_id in nodes:
            add_edge(cnt.later_signal_id, cnt.contention_id, "contends_with", cnt.analog_score.confidence_0_100)

    ordered_nodes = tuple(sorted(nodes.values(), key=lambda n: (n.node_type, n.node_id)))
    ordered_edges = tuple(sorted(edges.values(), key=lambda e: (e.relation, e.edge_id)))
    return (ordered_nodes, ordered_edges)


def synthesize_with_cloud_slot(
    bundle: AnalysisBundle,
    *,
    grid: NodeGrid,
    inference_mode: str,
) -> str:
    """Optional HTTPS-only cloud synthesis slot (never uses local inference daemons)."""
    if inference_mode == "deterministic_zero_llm":
        return ""
    slots = grid.const("cloud_adapter_slots")
    slot = slots.get(inference_mode)
    if not isinstance(slot, dict):
        return ""
    api_url = os.environ.get(str(slot["api_url_env"]), "").strip()
    api_key = os.environ.get(str(slot["api_key_env"]), "").strip()
    model = os.environ.get(str(slot["model_env"]), str(slot["default_model"])).strip()
    if not api_url or not api_key:
        return ""
    if not api_url.lower().startswith("https://"):
        raise ValueError("Cloud synthesis slot requires an https:// endpoint URL")
    redaction_cfg = load_json_config(_REDACTION_FILENAME)
    for bad_pat in redaction_cfg.get("disallowed_local_inference_patterns", []):
        if re.search(str(bad_pat), api_url, re.IGNORECASE):
            raise ValueError("Local inference daemon endpoints are disallowed")

    max_items = int(grid.const("cloud_max_items_prompt"))
    compact_context = {
        "sessions": bundle.session_count,
        "turns": bundle.turn_count,
        "top_topics": [t.label for t in bundle.topics[:max_items]],
        "top_directions": [d.statement for d in bundle.directions[:max_items]],
        "top_ideas": [i.statement for i in bundle.ideas[:max_items]],
        "top_repeated_questions": [q.canonical_question for q in bundle.repeated_questions[:max_items]],
    }
    prompt = (
        "Summarize the strategic themes, recurring directives, open ideas, and repeated friction "
        "from this redacted multi-harness session digest in concise plain words without em dashes:\n"
        + json.dumps(compact_context, sort_keys=True)
    )
    timeout = int(grid.const("http_timeout_seconds"))
    max_tokens = int(grid.const("cloud_max_tokens"))

    if inference_mode == "cloud_openai_compat_https":
        body = json.dumps(
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
    else:
        body = json.dumps(
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            decoded = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return ""

    if isinstance(decoded, dict):
        choices = decoded.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
            if isinstance(msg.get("content"), str):
                return msg["content"].strip()
        content = decoded.get("content")
        if isinstance(content, list) and content and isinstance(content[0], dict):
            if isinstance(content[0].get("text"), str):
                return content[0]["text"].strip()
    return ""


def analyze_sessions(
    sessions: list[CanonicalSession],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
    enable_cloud_synthesis: bool = False,
) -> AnalysisBundle:
    """Analyze canonical sessions across harnesses into directions, topics, ideas, questions, contentions, and graph."""
    sessions = sorted(sessions, key=lambda s: (s.started_utc, s.session_id))
    active = grid if grid is not None else load_grid()
    active_regime = regime or active.default_regime
    cell = active.resolve_cell(regime=active_regime)
    usable_floor = int(cell["default_usable_confidence_0_100"])
    taxonomy = load_analysis_taxonomy()
    stopwords = {str(w).lower() for w in taxonomy.get("stopwords", [])}

    turn_count = 0
    user_count = 0
    asst_count = 0
    secret_redactions = 0
    pii_redactions = 0
    harness_breakdown: dict[str, dict[str, int]] = {}
    tool_counts: Counter[str] = Counter()

    for session in sessions:
        entry = harness_breakdown.setdefault(
            session.harness_id,
            {"sessions": 0, "turns": 0, "user_prompts": 0, "assistant_responses": 0},
        )
        entry["sessions"] += 1
        for turn in session.turns:
            turn_count += 1
            entry["turns"] += 1
            secret_redactions += turn.secret_redactions
            pii_redactions += turn.pii_redactions
            if turn.role == "user":
                user_count += 1
                entry["user_prompts"] += 1
            elif turn.role == "assistant":
                asst_count += 1
                entry["assistant_responses"] += 1
            for tev in turn.tool_events:
                tool_counts[tev.tool_name] += 1

    top_k = int(cell["top_k_default"])
    top_tools = [
        {"tool_name": name, "count": count}
        for name, count in sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    ]

    directions, ideas = _extract_directions_and_ideas(
        sessions,
        taxonomy=taxonomy,
        stopwords=stopwords,
        grid=active,
        usable_floor=usable_floor,
    )
    repeated_questions = _extract_repeated_questions(
        sessions,
        taxonomy=taxonomy,
        stopwords=stopwords,
        grid=active,
        cell=cell,
        usable_floor=usable_floor,
    )
    topics = _extract_topics(
        sessions,
        taxonomy=taxonomy,
        stopwords=stopwords,
        grid=active,
        cell=cell,
        usable_floor=usable_floor,
    )
    contentions = _detect_contentions(
        directions,
        taxonomy=taxonomy,
        grid=active,
        usable_floor=usable_floor,
    )
    nodes, edges = _build_knowledge_graph(
        sessions,
        topics=topics,
        directions=directions,
        ideas=ideas,
        repeated_questions=repeated_questions,
        contentions=contentions,
        top_tools=top_tools,
        grid=active,
        usable_floor=usable_floor,
    )

    digest_payload = {
        "regime": active_regime,
        "usable_floor": usable_floor,
        "session_hashes": [s.session_sha256 for s in sessions],
        "direction_ids": [d.signal_id for d in directions],
        "idea_ids": [i.signal_id for i in ideas],
        "topic_ids": [t.topic_id for t in topics],
        "question_ids": [q.cluster_id for q in repeated_questions],
        "contention_ids": [c.contention_id for c in contentions],
    }
    analysis_hash = canonical_sha256(digest_payload)

    bundle = AnalysisBundle(
        analysis_sha256=analysis_hash,
        regime=active_regime,
        usable_confidence_0_100=usable_floor,
        session_count=len(sessions),
        turn_count=turn_count,
        user_prompt_count=user_count,
        assistant_response_count=asst_count,
        secret_redaction_count=secret_redactions,
        pii_redaction_count=pii_redactions,
        harness_breakdown=dict(sorted(harness_breakdown.items())),
        top_tools=top_tools,
        directions=directions,
        ideas=ideas,
        topics=topics,
        repeated_questions=repeated_questions,
        contentions=contentions,
        nodes=nodes,
        edges=edges,
    )

    if enable_cloud_synthesis:
        summary = synthesize_with_cloud_slot(
            bundle,
            grid=active,
            inference_mode=str(cell["inference_mode"]),
        )
        if summary:
            bundle = AnalysisBundle(
                analysis_sha256=bundle.analysis_sha256,
                regime=bundle.regime,
                usable_confidence_0_100=bundle.usable_confidence_0_100,
                session_count=bundle.session_count,
                turn_count=bundle.turn_count,
                user_prompt_count=bundle.user_prompt_count,
                assistant_response_count=bundle.assistant_response_count,
                secret_redaction_count=bundle.secret_redaction_count,
                pii_redaction_count=bundle.pii_redaction_count,
                harness_breakdown=bundle.harness_breakdown,
                top_tools=bundle.top_tools,
                directions=bundle.directions,
                ideas=bundle.ideas,
                topics=bundle.topics,
                repeated_questions=bundle.repeated_questions,
                contentions=bundle.contentions,
                nodes=bundle.nodes,
                edges=bundle.edges,
                cloud_synthesis_summary=summary,
            )

    return bundle
