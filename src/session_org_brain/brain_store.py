"""Unified Org Brain SQLite store: combined graph and vector database with FTS5 and append-only receipts."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analyzer import clamp_analog, cosine_similarity, embed_text, load_analysis_taxonomy, tokenize_terms
from .canonical import canonical_sha256
from .grid_runtime import NodeGrid, load_grid
from .models import AnalysisBundle, CanonicalSession, DiscoveredSource

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    harness_id TEXT NOT NULL,
    adapter TEXT NOT NULL,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    modified_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    harness_id TEXT NOT NULL,
    adapter TEXT NOT NULL,
    source_path TEXT NOT NULL,
    title TEXT NOT NULL,
    workspace_hint TEXT NOT NULL,
    started_utc TEXT NOT NULL,
    ended_utc TEXT NOT NULL,
    model_hint TEXT NOT NULL,
    turn_count INTEGER NOT NULL,
    session_sha256 TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    harness_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    model TEXT NOT NULL,
    token_input INTEGER NOT NULL,
    token_output INTEGER NOT NULL,
    tool_events_json TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    secret_redactions INTEGER NOT NULL,
    pii_redactions INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    turn_id UNINDEXED,
    session_id UNINDEXED,
    harness_id UNINDEXED,
    role UNINDEXED,
    text
);

CREATE TABLE IF NOT EXISTS signals (
    signal_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    category TEXT NOT NULL,
    statement TEXT NOT NULL,
    keywords_json TEXT NOT NULL,
    harness_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    polarity TEXT NOT NULL,
    confidence_0_100 INTEGER NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS topics (
    topic_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    keywords_json TEXT NOT NULL,
    turn_count INTEGER NOT NULL,
    session_count INTEGER NOT NULL,
    harnesses_json TEXT NOT NULL,
    first_seen_utc TEXT NOT NULL,
    last_seen_utc TEXT NOT NULL,
    sample_snippets_json TEXT NOT NULL,
    session_ids_json TEXT NOT NULL,
    confidence_0_100 INTEGER NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repeated_questions (
    cluster_id TEXT PRIMARY KEY,
    canonical_question TEXT NOT NULL,
    occurrence_count INTEGER NOT NULL,
    session_count INTEGER NOT NULL,
    harnesses_json TEXT NOT NULL,
    resolved_count INTEGER NOT NULL,
    unresolved_count INTEGER NOT NULL,
    first_asked_utc TEXT NOT NULL,
    last_asked_utc TEXT NOT NULL,
    variants_json TEXT NOT NULL,
    session_ids_json TEXT NOT NULL,
    confidence_0_100 INTEGER NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contentions (
    contention_id TEXT PRIMARY KEY,
    shared_terms_json TEXT NOT NULL,
    earlier_signal_id TEXT NOT NULL,
    earlier_statement TEXT NOT NULL,
    earlier_harness TEXT NOT NULL,
    earlier_utc TEXT NOT NULL,
    later_signal_id TEXT NOT NULL,
    later_statement TEXT NOT NULL,
    later_harness TEXT NOT NULL,
    later_utc TEXT NOT NULL,
    confidence_0_100 INTEGER NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_nodes (
    node_id TEXT PRIMARY KEY,
    node_type TEXT NOT NULL,
    label TEXT NOT NULL,
    summary TEXT NOT NULL,
    confidence_0_100 INTEGER NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS graph_nodes_fts USING fts5(
    node_id UNINDEXED,
    node_type UNINDEXED,
    label,
    summary
);

CREATE TABLE IF NOT EXISTS graph_edges (
    edge_id TEXT PRIMARY KEY,
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight_0_100 INTEGER NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON graph_edges(src_id);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON graph_edges(dst_id);

CREATE TABLE IF NOT EXISTS vectors (
    item_id TEXT PRIMARY KEY,
    item_type TEXT NOT NULL,
    label TEXT NOT NULL,
    summary TEXT NOT NULL,
    confidence_0_100 INTEGER NOT NULL,
    dimensions INTEGER NOT NULL,
    vector_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS receipts (
    receipt_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_utc TEXT NOT NULL,
    regime TEXT NOT NULL,
    analysis_sha256 TEXT NOT NULL,
    prev_receipt_sha256 TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
"""


class OrgBrainStore:
    """Multi-writer safe SQLite combined graph and vector database for the Org Brain."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        grid: NodeGrid | None = None,
        regime: str | None = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.grid = grid if grid is not None else load_grid()
        self.regime = regime or self.grid.default_regime
        self.cell = self.grid.resolve_cell(regime=self.regime)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        busy_ms = int(self.cell["sqlite_busy_timeout_ms"])
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA busy_timeout={busy_ms}")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        finally:
            conn.close()

    def write_bundle(
        self,
        *,
        sources: list[DiscoveredSource],
        sessions: list[CanonicalSession],
        bundle: AnalysisBundle,
    ) -> dict[str, Any]:
        """Persist sources, sessions, insights, graph, 384-d vectors, and an append-only receipt."""
        taxonomy = load_analysis_taxonomy()
        stopwords = {str(w).lower() for w in taxonomy.get("stopwords", [])}
        embed_dim = int(self.cell["embedding_dimensions"])

        conn = self._connect()
        try:
            with conn:
                for src in sources:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO sources
                        (source_id, harness_id, adapter, kind, path, size_bytes, modified_utc)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            src.source_id,
                            src.harness_id,
                            src.adapter,
                            src.kind,
                            src.path,
                            src.size_bytes,
                            src.modified_utc,
                        ),
                    )

                for sess in sessions:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO sessions
                        (session_id, harness_id, adapter, source_path, title, workspace_hint,
                         started_utc, ended_utc, model_hint, turn_count, session_sha256)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sess.session_id,
                            sess.harness_id,
                            sess.adapter,
                            sess.source_path,
                            sess.title,
                            sess.workspace_hint,
                            sess.started_utc,
                            sess.ended_utc,
                            sess.model_hint,
                            len(sess.turns),
                            sess.session_sha256,
                        ),
                    )
                    for turn in sess.turns:
                        exists = conn.execute(
                            "SELECT 1 FROM turns WHERE turn_id = ?",
                            (turn.turn_id,),
                        ).fetchone()
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO turns
                            (turn_id, session_id, harness_id, ordinal, role, text, timestamp_utc,
                             model, token_input, token_output, tool_events_json, content_sha256,
                             secret_redactions, pii_redactions)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                turn.turn_id,
                                turn.session_id,
                                turn.harness_id,
                                turn.ordinal,
                                turn.role,
                                turn.text,
                                turn.timestamp_utc,
                                turn.model,
                                turn.token_input,
                                turn.token_output,
                                json.dumps([ev.to_dict() for ev in turn.tool_events], sort_keys=True),
                                turn.content_sha256,
                                turn.secret_redactions,
                                turn.pii_redactions,
                            ),
                        )
                        if exists is None and turn.text:
                            conn.execute(
                                """
                                INSERT INTO turns_fts (turn_id, session_id, harness_id, role, text)
                                VALUES (?, ?, ?, ?, ?)
                                """,
                                (turn.turn_id, turn.session_id, turn.harness_id, turn.role, turn.text),
                            )

                for sig in bundle.directions + bundle.ideas:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO signals
                        (signal_id, kind, category, statement, keywords_json, harness_id,
                         session_id, turn_id, timestamp_utc, polarity, confidence_0_100, reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sig.signal_id,
                            sig.kind,
                            sig.category,
                            sig.statement,
                            json.dumps(list(sig.keywords), sort_keys=True),
                            sig.harness_id,
                            sig.session_id,
                            sig.turn_id,
                            sig.timestamp_utc,
                            sig.polarity,
                            sig.analog_score.confidence_0_100,
                            sig.analog_score.reason,
                        ),
                    )

                for topic in bundle.topics:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO topics
                        (topic_id, label, keywords_json, turn_count, session_count, harnesses_json,
                         first_seen_utc, last_seen_utc, sample_snippets_json, session_ids_json,
                         confidence_0_100, reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            topic.topic_id,
                            topic.label,
                            json.dumps(list(topic.keywords), sort_keys=True),
                            topic.turn_count,
                            topic.session_count,
                            json.dumps(list(topic.harnesses), sort_keys=True),
                            topic.first_seen_utc,
                            topic.last_seen_utc,
                            json.dumps(list(topic.sample_snippets), sort_keys=True),
                            json.dumps(list(topic.session_ids), sort_keys=True),
                            topic.analog_score.confidence_0_100,
                            topic.analog_score.reason,
                        ),
                    )

                for rq in bundle.repeated_questions:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO repeated_questions
                        (cluster_id, canonical_question, occurrence_count, session_count, harnesses_json,
                         resolved_count, unresolved_count, first_asked_utc, last_asked_utc,
                         variants_json, session_ids_json, confidence_0_100, reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rq.cluster_id,
                            rq.canonical_question,
                            rq.occurrence_count,
                            rq.session_count,
                            json.dumps(list(rq.harnesses), sort_keys=True),
                            rq.resolved_count,
                            rq.unresolved_count,
                            rq.first_asked_utc,
                            rq.last_asked_utc,
                            json.dumps(list(rq.variants), sort_keys=True),
                            json.dumps(list(rq.session_ids), sort_keys=True),
                            rq.analog_score.confidence_0_100,
                            rq.analog_score.reason,
                        ),
                    )

                for cnt in bundle.contentions:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO contentions
                        (contention_id, shared_terms_json, earlier_signal_id, earlier_statement,
                         earlier_harness, earlier_utc, later_signal_id, later_statement,
                         later_harness, later_utc, confidence_0_100, reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cnt.contention_id,
                            json.dumps(list(cnt.shared_terms), sort_keys=True),
                            cnt.earlier_signal_id,
                            cnt.earlier_statement,
                            cnt.earlier_harness,
                            cnt.earlier_utc,
                            cnt.later_signal_id,
                            cnt.later_statement,
                            cnt.later_harness,
                            cnt.later_utc,
                            cnt.analog_score.confidence_0_100,
                            cnt.analog_score.reason,
                        ),
                    )

                for node in bundle.nodes:
                    exists = conn.execute(
                        "SELECT 1 FROM graph_nodes WHERE node_id = ?",
                        (node.node_id,),
                    ).fetchone()
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO graph_nodes
                        (node_id, node_type, label, summary, confidence_0_100, metadata_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            node.node_id,
                            node.node_type,
                            node.label,
                            node.summary,
                            node.confidence_0_100,
                            json.dumps(node.metadata, sort_keys=True),
                        ),
                    )
                    if exists is None:
                        conn.execute(
                            """
                            INSERT INTO graph_nodes_fts (node_id, node_type, label, summary)
                            VALUES (?, ?, ?, ?)
                            """,
                            (node.node_id, node.node_type, node.label, node.summary),
                        )
                    vec = embed_text(
                        f"{node.label}\n{node.summary}",
                        dimensions=embed_dim,
                        grid=self.grid,
                        stopwords=stopwords,
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO vectors
                        (item_id, item_type, label, summary, confidence_0_100, dimensions, vector_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            node.node_id,
                            node.node_type,
                            node.label,
                            node.summary,
                            node.confidence_0_100,
                            embed_dim,
                            json.dumps(vec),
                        ),
                    )

                for edge in bundle.edges:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO graph_edges
                        (edge_id, src_id, dst_id, relation, weight_0_100, metadata_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            edge.edge_id,
                            edge.src_id,
                            edge.dst_id,
                            edge.relation,
                            edge.weight_0_100,
                            json.dumps(edge.metadata, sort_keys=True),
                        ),
                    )

                prev_row = conn.execute(
                    "SELECT receipt_sha256 FROM receipts ORDER BY receipt_seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(prev_row["receipt_sha256"]) if prev_row is not None else "genesis"
                recorded_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                summary = {
                    "sources": len(sources),
                    "sessions": bundle.session_count,
                    "turns": bundle.turn_count,
                    "directions": len(bundle.directions),
                    "ideas": len(bundle.ideas),
                    "topics": len(bundle.topics),
                    "repeated_questions": len(bundle.repeated_questions),
                    "contentions": len(bundle.contentions),
                    "nodes": len(bundle.nodes),
                    "edges": len(bundle.edges),
                }
                receipt_hash = canonical_sha256(
                    {
                        "prev_receipt_sha256": prev_hash,
                        "analysis_sha256": bundle.analysis_sha256,
                        "regime": bundle.regime,
                        "summary": summary,
                    }
                )
                conn.execute(
                    """
                    INSERT INTO receipts
                    (recorded_utc, regime, analysis_sha256, prev_receipt_sha256, receipt_sha256, summary_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        recorded_utc,
                        bundle.regime,
                        bundle.analysis_sha256,
                        prev_hash,
                        receipt_hash,
                        json.dumps(summary, sort_keys=True),
                    ),
                )
                return {
                    "db_path": str(self.db_path),
                    "recorded_utc": recorded_utc,
                    "analysis_sha256": bundle.analysis_sha256,
                    "prev_receipt_sha256": prev_hash,
                    "receipt_sha256": receipt_hash,
                    "summary": summary,
                }
        finally:
            conn.close()

    def query_brain(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_confidence_0_100: int | None = None,
        item_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Hybrid vector + lexical + graph query returning 0-100 analog scored Org Brain matches."""
        taxonomy = load_analysis_taxonomy()
        stopwords = {str(w).lower() for w in taxonomy.get("stopwords", [])}
        embed_dim = int(self.cell["embedding_dimensions"])
        min_tok_len = int(self.grid.const("min_token_length"))
        scale_max = float(self.grid.const("analog_scale_max"))
        vec_w = float(self.grid.const("hybrid_vector_weight_pct")) / scale_max
        lex_w = float(self.grid.const("hybrid_lexical_weight_pct")) / scale_max
        graph_w = float(self.grid.const("hybrid_graph_weight_pct")) / scale_max
        limit = top_k if top_k is not None else int(self.cell["top_k_default"])
        floor = (
            min_confidence_0_100
            if min_confidence_0_100 is not None
            else int(self.cell["default_usable_confidence_0_100"])
        )

        q_vec = embed_text(query, dimensions=embed_dim, grid=self.grid, stopwords=stopwords)
        q_terms = set(tokenize_terms(query, stopwords=stopwords, min_len=min_tok_len))
        allowed_types = set(item_types) if item_types else None

        conn = self._connect()
        try:
            degree_rows = conn.execute(
                """
                SELECT node_id, COUNT(*) AS deg FROM (
                    SELECT src_id AS node_id FROM graph_edges
                    UNION ALL
                    SELECT dst_id AS node_id FROM graph_edges
                ) GROUP BY node_id
                """
            ).fetchall()
            degrees = {str(r["node_id"]): int(r["deg"]) for r in degree_rows}
            max_deg = max(degrees.values()) if degrees else 1

            rows = conn.execute(
                "SELECT item_id, item_type, label, summary, confidence_0_100, vector_json FROM vectors"
            ).fetchall()
            scored: list[dict[str, Any]] = []
            for row in rows:
                itype = str(row["item_type"])
                if allowed_types is not None and itype not in allowed_types:
                    continue
                item_id = str(row["item_id"])
                label = str(row["label"])
                summary = str(row["summary"])
                stored_conf = int(row["confidence_0_100"])
                vec = json.loads(str(row["vector_json"]))
                cos = max(0.0, cosine_similarity(q_vec, vec))
                doc_terms = set(tokenize_terms(f"{label} {summary}", stopwords=stopwords, min_len=min_tok_len))
                overlap = (
                    float(len(q_terms & doc_terms)) / float(len(q_terms))
                    if q_terms
                    else 0.0
                )
                graph_norm = float(degrees.get(item_id, 0)) / float(max(1, max_deg))
                if cos <= 0.0 and overlap <= 0.0:
                    continue

                relevance_0_100 = clamp_analog(
                    ((cos * vec_w) + (overlap * lex_w) + (graph_norm * graph_w)) * scale_max,
                    self.grid,
                )
                combined_conf = clamp_analog(
                    (float(relevance_0_100) + float(stored_conf)) / float(len([vec_w, lex_w])),
                    self.grid,
                )
                if combined_conf < floor:
                    continue
                scored.append(
                    {
                        "item_id": item_id,
                        "item_type": itype,
                        "label": label,
                        "summary": summary,
                        "confidence_0_100": combined_conf,
                        "usable_floor_0_100": floor,
                        "vector_0_100": clamp_analog(cos * scale_max, self.grid),
                        "lexical_0_100": clamp_analog(overlap * scale_max, self.grid),
                        "graph_0_100": clamp_analog(graph_norm * scale_max, self.grid),
                        "reason": (
                            f"Hybrid match combining vector ({clamp_analog(cos * scale_max, self.grid)}/100), "
                            f"lexical ({clamp_analog(overlap * scale_max, self.grid)}/100), "
                            f"and graph connectivity ({clamp_analog(graph_norm * scale_max, self.grid)}/100)."
                        ),
                    }
                )
            scored.sort(key=lambda item: (-item["confidence_0_100"], -item["lexical_0_100"], item["item_id"]))
            return {
                "query": query,
                "min_confidence_0_100": floor,
                "result_count": len(scored[:limit]),
                "results": scored[:limit],
            }
        finally:
            conn.close()

    def traverse_graph(self, start_node_id: str, *, max_hops: int | None = None) -> dict[str, Any]:
        """Run cycle-safe recursive CTE traversal from a graph node across 1..N hops."""
        hops = max_hops if max_hops is not None else int(self.cell["graph_max_hops"])
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                WITH RECURSIVE walk(node_id, depth, path) AS (
                    SELECT ?, 0, ?
                    UNION ALL
                    SELECT e.dst_id, w.depth + 1, w.path || '|' || e.dst_id
                    FROM walk w
                    JOIN graph_edges e ON e.src_id = w.node_id
                    WHERE w.depth < ? AND instr(w.path, '|' || e.dst_id) = 0
                    UNION ALL
                    SELECT e.src_id, w.depth + 1, w.path || '|' || e.src_id
                    FROM walk w
                    JOIN graph_edges e ON e.dst_id = w.node_id
                    WHERE w.depth < ? AND instr(w.path, '|' || e.src_id) = 0
                )
                SELECT DISTINCT w.node_id, MIN(w.depth) AS min_depth,
                       n.node_type, n.label, n.summary, n.confidence_0_100
                FROM walk w
                LEFT JOIN graph_nodes n ON n.node_id = w.node_id
                GROUP BY w.node_id
                ORDER BY min_depth ASC, w.node_id ASC
                """,
                (start_node_id, f"|{start_node_id}", hops, hops),
            ).fetchall()
            visited_ids = {str(r["node_id"]) for r in rows}
            edge_rows = conn.execute(
                "SELECT edge_id, src_id, dst_id, relation, weight_0_100 FROM graph_edges"
            ).fetchall()
            sub_edges = [
                {
                    "edge_id": str(r["edge_id"]),
                    "src_id": str(r["src_id"]),
                    "dst_id": str(r["dst_id"]),
                    "relation": str(r["relation"]),
                    "weight_0_100": int(r["weight_0_100"]),
                }
                for r in edge_rows
                if str(r["src_id"]) in visited_ids and str(r["dst_id"]) in visited_ids
            ]
            return {
                "start_node_id": start_node_id,
                "max_hops": hops,
                "nodes": [
                    {
                        "node_id": str(r["node_id"]),
                        "depth": int(r["min_depth"]),
                        "node_type": str(r["node_type"] or "unknown"),
                        "label": str(r["label"] or r["node_id"]),
                        "summary": str(r["summary"] or ""),
                        "confidence_0_100": int(r["confidence_0_100"] or 0),
                    }
                    for r in rows
                ],
                "edges": sub_edges,
            }
        finally:
            conn.close()

    def get_stats(self) -> dict[str, Any]:
        """Return live counts across all Org Brain tables and receipts."""
        conn = self._connect()
        try:
            counts: dict[str, int] = {}
            for tbl in (
                "sources",
                "sessions",
                "turns",
                "signals",
                "topics",
                "repeated_questions",
                "contentions",
                "graph_nodes",
                "graph_edges",
                "vectors",
                "receipts",
            ):
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
                counts[tbl] = int(row["cnt"]) if row is not None else 0
            latest = conn.execute(
                "SELECT recorded_utc, regime, analysis_sha256, receipt_sha256 FROM receipts ORDER BY receipt_seq DESC LIMIT 1"
            ).fetchone()
            return {
                "db_path": str(self.db_path),
                "counts": counts,
                "latest_receipt": dict(latest) if latest is not None else None,
            }
        finally:
            conn.close()

    def list_receipts(self) -> list[dict[str, Any]]:
        """Return the complete append-only SHA-256 receipt chain."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT receipt_seq, recorded_utc, regime, analysis_sha256,
                       prev_receipt_sha256, receipt_sha256, summary_json
                FROM receipts
                ORDER BY receipt_seq ASC
                """
            ).fetchall()
            return [
                {
                    "receipt_seq": int(r["receipt_seq"]),
                    "recorded_utc": str(r["recorded_utc"]),
                    "regime": str(r["regime"]),
                    "analysis_sha256": str(r["analysis_sha256"]),
                    "prev_receipt_sha256": str(r["prev_receipt_sha256"]),
                    "receipt_sha256": str(r["receipt_sha256"]),
                    "summary": json.loads(str(r["summary_json"])),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def list_insights(self, kind: str, *, min_confidence_0_100: int | None = None) -> list[dict[str, Any]]:
        """Return stored directions, ideas, topics, repeated_questions, or contentions above floor."""
        floor = (
            min_confidence_0_100
            if min_confidence_0_100 is not None
            else int(self.cell["default_usable_confidence_0_100"])
        )
        conn = self._connect()
        try:
            if kind in {"direction", "idea"}:
                rows = conn.execute(
                    """
                    SELECT signal_id, kind, category, statement, keywords_json, harness_id,
                           session_id, timestamp_utc, polarity, confidence_0_100, reason
                    FROM signals
                    WHERE kind = ? AND confidence_0_100 >= ?
                    ORDER BY confidence_0_100 DESC, signal_id ASC
                    """,
                    (kind, floor),
                ).fetchall()
                return [
                    {
                        "signal_id": str(r["signal_id"]),
                        "kind": str(r["kind"]),
                        "category": str(r["category"]),
                        "statement": str(r["statement"]),
                        "keywords": json.loads(str(r["keywords_json"])),
                        "harness_id": str(r["harness_id"]),
                        "session_id": str(r["session_id"]),
                        "timestamp_utc": str(r["timestamp_utc"]),
                        "polarity": str(r["polarity"]),
                        "confidence_0_100": int(r["confidence_0_100"]),
                        "reason": str(r["reason"]),
                    }
                    for r in rows
                ]
            if kind == "topic":
                rows = conn.execute(
                    """
                    SELECT topic_id, label, keywords_json, turn_count, session_count,
                           harnesses_json, first_seen_utc, last_seen_utc, confidence_0_100, reason
                    FROM topics
                    WHERE confidence_0_100 >= ?
                    ORDER BY session_count DESC, confidence_0_100 DESC
                    """,
                    (floor,),
                ).fetchall()
                return [
                    {
                        "topic_id": str(r["topic_id"]),
                        "label": str(r["label"]),
                        "keywords": json.loads(str(r["keywords_json"])),
                        "turn_count": int(r["turn_count"]),
                        "session_count": int(r["session_count"]),
                        "harnesses": json.loads(str(r["harnesses_json"])),
                        "first_seen_utc": str(r["first_seen_utc"]),
                        "last_seen_utc": str(r["last_seen_utc"]),
                        "confidence_0_100": int(r["confidence_0_100"]),
                        "reason": str(r["reason"]),
                    }
                    for r in rows
                ]
            if kind == "repeated_question":
                rows = conn.execute(
                    """
                    SELECT cluster_id, canonical_question, occurrence_count, session_count,
                           harnesses_json, resolved_count, unresolved_count, confidence_0_100, reason
                    FROM repeated_questions
                    WHERE confidence_0_100 >= ?
                    ORDER BY occurrence_count DESC, confidence_0_100 DESC
                    """,
                    (floor,),
                ).fetchall()
                return [
                    {
                        "cluster_id": str(r["cluster_id"]),
                        "canonical_question": str(r["canonical_question"]),
                        "occurrence_count": int(r["occurrence_count"]),
                        "session_count": int(r["session_count"]),
                        "harnesses": json.loads(str(r["harnesses_json"])),
                        "resolved_count": int(r["resolved_count"]),
                        "unresolved_count": int(r["unresolved_count"]),
                        "confidence_0_100": int(r["confidence_0_100"]),
                        "reason": str(r["reason"]),
                    }
                    for r in rows
                ]
            if kind == "contention":
                rows = conn.execute(
                    """
                    SELECT contention_id, shared_terms_json, earlier_statement, earlier_harness,
                           earlier_utc, later_statement, later_harness, later_utc,
                           confidence_0_100, reason
                    FROM contentions
                    WHERE confidence_0_100 >= ?
                    ORDER BY confidence_0_100 DESC
                    """,
                    (floor,),
                ).fetchall()
                return [
                    {
                        "contention_id": str(r["contention_id"]),
                        "shared_terms": json.loads(str(r["shared_terms_json"])),
                        "earlier_statement": str(r["earlier_statement"]),
                        "earlier_harness": str(r["earlier_harness"]),
                        "earlier_utc": str(r["earlier_utc"]),
                        "later_statement": str(r["later_statement"]),
                        "later_harness": str(r["later_harness"]),
                        "later_utc": str(r["later_utc"]),
                        "confidence_0_100": int(r["confidence_0_100"]),
                        "reason": str(r["reason"]),
                    }
                    for r in rows
                ]
            return []
        finally:
            conn.close()
