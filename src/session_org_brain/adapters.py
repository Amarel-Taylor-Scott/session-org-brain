"""Universal format adapters for 14+ coding agent harnesses and AI chat export archives."""

from __future__ import annotations

import html
import json
import re
import sqlite3
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .canonical import (
    TextCanonicalizerAndFirewall,
    canonical_sha256,
    normalize_timestamp,
    sha256_text,
    short_id,
)
from .discovery import load_harness_registry, sniff_source_format
from .grid_runtime import NodeGrid, load_grid
from .models import CanonicalSession, CanonicalTurn, DiscoveredSource, ToolEvent

_HTML_STYLE_SCRIPT_RE = re.compile(r"<(?:style|script)\b[^>]*>[\s\S]*?</(?:style|script)>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_BLOCK_RE = re.compile(r"</(?:div|p|li|tr|h[1-6]|br)>", re.IGNORECASE)
_MD_ROLE_RE = re.compile(r"^#{1,6}\s*(user|human|prompt|assistant|model|ai|system)\b[:\s-]*$", re.IGNORECASE)


@dataclass
class _DraftTurn:
    role: str
    text: str
    timestamp_utc: str = ""
    model: str = ""
    token_input: int = 0
    token_output: int = 0
    tool_events: list[ToolEvent] = field(default_factory=list)


@dataclass
class _DraftSession:
    raw_session_id: str
    harness_id: str
    adapter: str
    source_path: str
    title: str = ""
    workspace_hint: str = ""
    model_hint: str = ""
    turns: list[_DraftTurn] = field(default_factory=list)


def _normalize_role(raw_role: Any, role_aliases: dict[str, str]) -> str:
    cleaned = str(raw_role or "").strip().lower()
    return role_aliases.get(cleaned, "unknown")


def _extract_text_and_tools(content: Any) -> tuple[str, list[ToolEvent]]:
    """Extract readable text and tool invocations from arbitrary nested message content."""
    tools: list[ToolEvent] = []
    if content is None:
        return ("", tools)
    if isinstance(content, str):
        return (content, tools)
    if isinstance(content, dict):
        parts: list[str] = []
        ctype = str(content.get("type", "")).lower()
        if ctype in {"tool_use", "tool_call", "function_call", "toolrequest"}:
            name = str(content.get("name") or content.get("tool") or content.get("toolName") or "tool")
            call_id = str(content.get("id") or content.get("call_id") or "")
            tools.append(ToolEvent(tool_name=name, status="invoked", call_id=call_id))
            return ("", tools)
        if ctype == "tool_result":
            name = str(content.get("name") or content.get("tool_name") or "tool_result")
            call_id = str(content.get("tool_use_id") or content.get("call_id") or "")
            tools.append(ToolEvent(tool_name=name, status="completed", call_id=call_id))
            inner = content.get("content")
            if isinstance(inner, str):
                parts.append(inner)
            return ("\n".join(parts), tools)
        if isinstance(content.get("parts"), list):
            for item in content["parts"]:
                sub_text, sub_tools = _extract_text_and_tools(item)
                if sub_text:
                    parts.append(sub_text)
                tools.extend(sub_tools)
        for key in ("text", "content", "value", "message", "output_text", "input_text"):
            val = content.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val)
            elif isinstance(val, (list, dict)) and key == "content":
                sub_text, sub_tools = _extract_text_and_tools(val)
                if sub_text:
                    parts.append(sub_text)
                tools.extend(sub_tools)
        return ("\n".join(p for p in parts if p.strip()), tools)
    if isinstance(content, list):
        parts_list: list[str] = []
        for item in content:
            sub_text, sub_tools = _extract_text_and_tools(item)
            if sub_text:
                parts_list.append(sub_text)
            tools.extend(sub_tools)
        return ("\n".join(p for p in parts_list if p.strip()), tools)
    return (str(content), tools)


def _open_sqlite_readonly(path: Path, busy_timeout_ms: int) -> sqlite3.Connection | None:
    encoded = quote(str(path), safe="/:")
    for suffix in ("?mode=ro", "?mode=ro&immutable=1"):
        try:
            conn = sqlite3.connect(f"file:{encoded}{suffix}", uri=True)
            conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error:
            continue
    return None


def _finalize_sessions(
    drafts: list[_DraftSession],
    *,
    firewall: TextCanonicalizerAndFirewall,
    grid: NodeGrid,
    cell: dict[str, Any],
) -> list[CanonicalSession]:
    redact_secrets = bool(cell["redact_secrets_fail_closed"])
    redact_pii = bool(cell["redact_pii_addresses"])
    max_turns = int(cell["max_turns_per_session"])
    max_chars = int(grid.const("max_turn_text_chars"))
    title_max = int(grid.const("title_max_chars"))

    sessions: list[CanonicalSession] = []
    for draft in drafts:
        clean_turns: list[CanonicalTurn] = []
        timestamps: list[str] = []
        model_hint = draft.model_hint
        seen_turn_fingerprints: set[str] = set()

        for raw_turn in draft.turns:
            if len(clean_turns) >= max_turns:
                break
            receipt = firewall.scrub(
                raw_turn.text,
                redact_secrets=redact_secrets,
                redact_pii=redact_pii,
            )
            body = receipt.clean_text[:max_chars].strip()
            if not body and not raw_turn.tool_events:
                continue
            dedup_key = sha256_text(f"{raw_turn.role}|{raw_turn.timestamp_utc}|{body}")
            if dedup_key in seen_turn_fingerprints:
                continue
            seen_turn_fingerprints.add(dedup_key)

            ordinal = len(clean_turns)
            ts = normalize_timestamp(raw_turn.timestamp_utc, grid=grid)
            if ts:
                timestamps.append(ts)
            if not model_hint and raw_turn.model:
                model_hint = raw_turn.model

            session_uid = f"sess_{short_id(f'{draft.harness_id}|{draft.raw_session_id}|{draft.source_path}', grid=grid)}"
            turn_uid = f"turn_{short_id(f'{session_uid}|{ordinal}|{dedup_key}', grid=grid)}"
            clean_turns.append(
                CanonicalTurn(
                    turn_id=turn_uid,
                    session_id=session_uid,
                    harness_id=draft.harness_id,
                    ordinal=ordinal,
                    role=raw_turn.role,
                    text=body,
                    timestamp_utc=ts,
                    model=raw_turn.model,
                    token_input=max(0, int(raw_turn.token_input)),
                    token_output=max(0, int(raw_turn.token_output)),
                    tool_events=tuple(raw_turn.tool_events),
                    content_sha256=dedup_key,
                    secret_redactions=receipt.secret_hits,
                    pii_redactions=receipt.pii_hits,
                )
            )

        if not clean_turns:
            continue

        title_text = firewall.scrub(
            draft.title,
            redact_secrets=redact_secrets,
            redact_pii=redact_pii,
        ).clean_text
        if not title_text:
            for turn in clean_turns:
                if turn.role == "user" and turn.text:
                    title_text = turn.text.splitlines()[0]
                    break
        if not title_text:
            title_text = draft.raw_session_id
        title_text = title_text[:title_max].strip()

        sorted_ts = sorted(timestamps)
        started_utc = sorted_ts[0] if sorted_ts else ""
        ended_utc = sorted_ts[-1] if sorted_ts else ""
        session_uid = clean_turns[0].session_id
        session_hash = canonical_sha256(
            {
                "harness_id": draft.harness_id,
                "session_id": session_uid,
                "turn_hashes": [t.content_sha256 for t in clean_turns],
            }
        )
        sessions.append(
            CanonicalSession(
                session_id=session_uid,
                harness_id=draft.harness_id,
                adapter=draft.adapter,
                source_path=draft.source_path,
                title=title_text,
                workspace_hint=draft.workspace_hint,
                started_utc=started_utc,
                ended_utc=ended_utc,
                model_hint=model_hint,
                turns=tuple(clean_turns),
                session_sha256=session_hash,
            )
        )
    sessions.sort(key=lambda s: (s.started_utc, s.session_id))
    return sessions


def _parse_codex_jsonl(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    by_session: dict[str, _DraftSession] = {}
    default_sid = path.stem
    current_model = ""
    current_cwd = ""

    def ensure_session(sid: str) -> _DraftSession:
        if sid not in by_session:
            by_session[sid] = _DraftSession(
                raw_session_id=sid,
                harness_id="codex",
                adapter="codex_jsonl",
                source_path=str(path),
                workspace_hint=current_cwd,
                model_hint=current_model,
            )
        return by_session[sid]

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            if "session_id" in obj and "text" in obj and "type" not in obj:
                sid = str(obj.get("session_id") or default_sid)
                sess = ensure_session(sid)
                sess.turns.append(
                    _DraftTurn(
                        role="user",
                        text=str(obj.get("text", "")),
                        timestamp_utc=normalize_timestamp(obj.get("ts"), grid=grid),
                    )
                )
                continue

            rec_type = str(obj.get("type", ""))
            payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
            ts = normalize_timestamp(obj.get("timestamp"), grid=grid)

            if rec_type == "session_meta":
                default_sid = str(payload.get("session_id") or payload.get("id") or default_sid)
                current_cwd = str(payload.get("cwd") or current_cwd)
                sess = ensure_session(default_sid)
                if current_cwd and not sess.workspace_hint:
                    sess.workspace_hint = current_cwd
            elif rec_type == "turn_context":
                if payload.get("model"):
                    current_model = str(payload["model"])
                if payload.get("cwd"):
                    current_cwd = str(payload["cwd"])
                sess = ensure_session(default_sid)
                if current_model and not sess.model_hint:
                    sess.model_hint = current_model
            elif rec_type == "response_item":
                ptype = str(payload.get("type", ""))
                sess = ensure_session(default_sid)
                if ptype == "message":
                    role = _normalize_role(payload.get("role"), role_aliases)
                    if role == "system":
                        continue
                    text, tools = _extract_text_and_tools(payload.get("content"))
                    sess.turns.append(
                        _DraftTurn(
                            role=role,
                            text=text,
                            timestamp_utc=ts,
                            model=current_model,
                            tool_events=tools,
                        )
                    )
                elif ptype in {"function_call", "custom_tool_call"}:
                    tool_name = str(payload.get("name") or "codex_tool")
                    call_id = str(payload.get("call_id") or "")
                    sess.turns.append(
                        _DraftTurn(
                            role="tool",
                            text="",
                            timestamp_utc=ts,
                            model=current_model,
                            tool_events=[ToolEvent(tool_name=tool_name, status="invoked", call_id=call_id)],
                        )
                    )
            elif rec_type == "event_msg":
                ptype = str(payload.get("type", ""))
                sess = ensure_session(default_sid)
                if ptype == "user_message":
                    msg_text = str(payload.get("message") or payload.get("text") or "")
                    if msg_text:
                        sess.turns.append(
                            _DraftTurn(role="user", text=msg_text, timestamp_utc=ts, model=current_model)
                        )
                elif ptype == "agent_message":
                    msg_text = str(payload.get("message") or payload.get("text") or "")
                    if msg_text:
                        sess.turns.append(
                            _DraftTurn(role="assistant", text=msg_text, timestamp_utc=ts, model=current_model)
                        )
                elif ptype == "task_complete":
                    last_msg = str(payload.get("last_agent_message") or "")
                    if last_msg:
                        sess.turns.append(
                            _DraftTurn(role="assistant", text=last_msg, timestamp_utc=ts, model=current_model)
                        )

    return list(by_session.values())


def _parse_claude_code_jsonl(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    by_session: dict[str, _DraftSession] = {}

    def ensure_session(sid: str, cwd: str = "", model: str = "") -> _DraftSession:
        if sid not in by_session:
            by_session[sid] = _DraftSession(
                raw_session_id=sid,
                harness_id="claude_code",
                adapter="claude_code_jsonl",
                source_path=str(path),
                workspace_hint=cwd,
                model_hint=model,
            )
        sess = by_session[sid]
        if cwd and not sess.workspace_hint:
            sess.workspace_hint = cwd
        if model and not sess.model_hint:
            sess.model_hint = model
        return sess

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            if "display" in obj and "sessionId" in obj and "message" not in obj:
                sid = str(obj.get("sessionId") or path.stem)
                sess = ensure_session(sid, cwd=str(obj.get("project") or ""))
                sess.turns.append(
                    _DraftTurn(
                        role="user",
                        text=str(obj.get("display") or ""),
                        timestamp_utc=normalize_timestamp(obj.get("timestamp"), grid=grid),
                    )
                )
                continue

            rec_type = str(obj.get("type", ""))
            if rec_type not in {"user", "assistant"}:
                continue
            sid = str(obj.get("sessionId") or path.stem)
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            role = _normalize_role(msg.get("role") or rec_type, role_aliases)
            model = str(msg.get("model") or obj.get("requestedModel") or "")
            cwd = str(obj.get("cwd") or "")
            ts = normalize_timestamp(obj.get("timestamp") or obj.get("sentAtMs"), grid=grid)
            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            tok_in = int(usage.get("input_tokens") or 0)
            tok_out = int(usage.get("output_tokens") or 0)

            text, tools = _extract_text_and_tools(msg.get("content"))
            sess = ensure_session(sid, cwd=cwd, model=model)
            sess.turns.append(
                _DraftTurn(
                    role=role,
                    text=text,
                    timestamp_utc=ts,
                    model=model,
                    token_input=tok_in,
                    token_output=tok_out,
                    tool_events=tools,
                )
            )

    return list(by_session.values())


def _parse_opencode_sqlite(
    path: Path,
    role_aliases: dict[str, str],
    grid: NodeGrid,
    busy_timeout_ms: int,
) -> list[_DraftSession]:
    conn = _open_sqlite_readonly(path, busy_timeout_ms=busy_timeout_ms)
    if conn is None:
        return []
    drafts: dict[str, _DraftSession] = {}
    try:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if {"session", "message"}.issubset(tables):
            parts_by_msg: dict[str, list[dict[str, Any]]] = {}
            if "part" in tables:
                for row in conn.execute(
                    "SELECT message_id, data FROM part ORDER BY time_created ASC"
                ).fetchall():
                    try:
                        parsed = json.loads(str(row["data"]))
                        if isinstance(parsed, dict):
                            parts_by_msg.setdefault(str(row["message_id"]), []).append(parsed)
                    except json.JSONDecodeError:
                        continue
            for srow in conn.execute(
                "SELECT id, directory, title, model FROM session ORDER BY time_created ASC"
            ).fetchall():
                sid = str(srow["id"])
                drafts[sid] = _DraftSession(
                    raw_session_id=sid,
                    harness_id="opencode",
                    adapter="opencode_sqlite",
                    source_path=str(path),
                    title=str(srow["title"] or ""),
                    workspace_hint=str(srow["directory"] or ""),
                    model_hint=str(srow["model"] or ""),
                )
            for mrow in conn.execute(
                "SELECT id, session_id, time_created, data FROM message ORDER BY time_created ASC"
            ).fetchall():
                sid = str(mrow["session_id"])
                if sid not in drafts:
                    drafts[sid] = _DraftSession(
                        raw_session_id=sid,
                        harness_id="opencode",
                        adapter="opencode_sqlite",
                        source_path=str(path),
                    )
                try:
                    mdata = json.loads(str(mrow["data"]))
                except json.JSONDecodeError:
                    mdata = {}
                role = _normalize_role(mdata.get("role"), role_aliases)
                model = str(mdata.get("modelID") or mdata.get("model") or "")
                tokens = mdata.get("tokens") if isinstance(mdata.get("tokens"), dict) else {}
                tok_in = int(tokens.get("input") or 0)
                tok_out = int(tokens.get("output") or 0)
                texts: list[str] = []
                tools: list[ToolEvent] = []
                for pdata in parts_by_msg.get(str(mrow["id"]), []):
                    ptype = str(pdata.get("type", ""))
                    if ptype == "text" and pdata.get("text"):
                        texts.append(str(pdata["text"]))
                    elif ptype == "tool":
                        tools.append(
                            ToolEvent(
                                tool_name=str(pdata.get("tool") or pdata.get("name") or "tool"),
                                status="invoked",
                                call_id=str(pdata.get("callID") or pdata.get("id") or ""),
                            )
                        )
                if not texts and isinstance(mdata.get("summary"), dict) and mdata["summary"].get("title"):
                    texts.append(str(mdata["summary"]["title"]))
                drafts[sid].turns.append(
                    _DraftTurn(
                        role=role,
                        text="\n".join(texts),
                        timestamp_utc=normalize_timestamp(mrow["time_created"], grid=grid),
                        model=model,
                        token_input=tok_in,
                        token_output=tok_out,
                        tool_events=tools,
                    )
                )

        if {"session_v2", "session_message"}.issubset(tables):
            parts_v2: dict[str, list[dict[str, Any]]] = {}
            if "session_part" in tables:
                for row in conn.execute(
                    "SELECT message_id, type, data FROM session_part ORDER BY ordinal ASC"
                ).fetchall():
                    try:
                        parsed = json.loads(str(row["data"]))
                        if isinstance(parsed, dict):
                            parsed.setdefault("type", str(row["type"]))
                            parts_v2.setdefault(str(row["message_id"]), []).append(parsed)
                    except json.JSONDecodeError:
                        continue
            for srow in conn.execute(
                "SELECT id, directory, title, model FROM session_v2 ORDER BY time_created ASC"
            ).fetchall():
                sid = str(srow["id"])
                if sid in drafts and drafts[sid].turns:
                    continue
                drafts[sid] = _DraftSession(
                    raw_session_id=sid,
                    harness_id="opencode",
                    adapter="opencode_sqlite",
                    source_path=str(path),
                    title=str(srow["title"] or ""),
                    workspace_hint=str(srow["directory"] or ""),
                    model_hint=str(srow["model"] or ""),
                )
            for mrow in conn.execute(
                "SELECT id, session_id, type, time_created, data FROM session_message ORDER BY seq ASC"
            ).fetchall():
                sid = str(mrow["session_id"])
                if sid not in drafts:
                    drafts[sid] = _DraftSession(
                        raw_session_id=sid,
                        harness_id="opencode",
                        adapter="opencode_sqlite",
                        source_path=str(path),
                    )
                try:
                    mdata = json.loads(str(mrow["data"]))
                except json.JSONDecodeError:
                    mdata = {}
                role = _normalize_role(mdata.get("role") or mrow["type"], role_aliases)
                model = str(mdata.get("model") or "")
                texts_v2: list[str] = []
                tools_v2: list[ToolEvent] = []
                if isinstance(mdata.get("text"), str) and mdata["text"].strip():
                    texts_v2.append(mdata["text"])
                if mdata.get("content") is not None:
                    ctext, ctools = _extract_text_and_tools(mdata["content"])
                    if ctext:
                        texts_v2.append(ctext)
                    tools_v2.extend(ctools)
                for pdata in parts_v2.get(str(mrow["id"]), []):
                    ptype = str(pdata.get("type", ""))
                    if ptype == "text" and pdata.get("text"):
                        texts_v2.append(str(pdata["text"]))
                    elif ptype == "tool":
                        tools_v2.append(
                            ToolEvent(
                                tool_name=str(pdata.get("name") or pdata.get("tool") or "tool"),
                                status="invoked",
                                call_id=str(pdata.get("id") or ""),
                            )
                        )
                drafts[sid].turns.append(
                    _DraftTurn(
                        role=role,
                        text="\n".join(texts_v2),
                        timestamp_utc=normalize_timestamp(mrow["time_created"], grid=grid),
                        model=model,
                        tool_events=tools_v2,
                    )
                )
    finally:
        conn.close()
    return list(drafts.values())


def _parse_antigravity_jsonl(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    by_session: dict[str, _DraftSession] = {}
    conv_id = path.parent.parent.parent.name if path.name == "transcript.jsonl" else path.stem

    def ensure_session(sid: str, workspace: str = "") -> _DraftSession:
        if sid not in by_session:
            by_session[sid] = _DraftSession(
                raw_session_id=sid,
                harness_id="antigravity",
                adapter="antigravity_jsonl",
                source_path=str(path),
                workspace_hint=workspace,
            )
        return by_session[sid]

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            if "conversationId" in obj and "display" in obj:
                sid = str(obj.get("conversationId") or conv_id)
                sess = ensure_session(sid, workspace=str(obj.get("workspace") or ""))
                sess.turns.append(
                    _DraftTurn(
                        role="user",
                        text=str(obj.get("display") or ""),
                        timestamp_utc=normalize_timestamp(obj.get("timestamp"), grid=grid),
                    )
                )
                continue

            step_type = str(obj.get("type", ""))
            source = str(obj.get("source", ""))
            ts = normalize_timestamp(obj.get("created_at"), grid=grid)
            sess = ensure_session(conv_id)

            if step_type == "USER_INPUT":
                text, tools = _extract_text_and_tools(obj.get("content"))
                sess.turns.append(_DraftTurn(role="user", text=text, timestamp_utc=ts, tool_events=tools))
            elif step_type == "PLANNER_RESPONSE":
                text, tools = _extract_text_and_tools(obj.get("content") or obj.get("response"))
                raw_calls = obj.get("tool_calls")
                if isinstance(raw_calls, list):
                    for call in raw_calls:
                        if isinstance(call, dict):
                            tname = str(call.get("name") or call.get("tool") or "tool")
                            tools.append(ToolEvent(tool_name=tname, status="invoked", call_id=str(call.get("id") or "")))
                sess.turns.append(
                    _DraftTurn(
                        role="assistant",
                        text=text,
                        timestamp_utc=ts,
                        token_input=int(obj.get("input_tokens") or 0),
                        token_output=int(obj.get("output_tokens") or 0),
                        tool_events=tools,
                    )
                )
            elif step_type == "GENERIC":
                role = _normalize_role(source or "assistant", role_aliases)
                if role == "system":
                    continue
                text, tools = _extract_text_and_tools(obj.get("content"))
                if text or tools:
                    sess.turns.append(_DraftTurn(role=role, text=text, timestamp_utc=ts, tool_events=tools))
    return list(by_session.values())


def _parse_goose_sqlite(
    path: Path,
    role_aliases: dict[str, str],
    grid: NodeGrid,
    busy_timeout_ms: int,
) -> list[_DraftSession]:
    conn = _open_sqlite_readonly(path, busy_timeout_ms=busy_timeout_ms)
    if conn is None:
        return []
    drafts: dict[str, _DraftSession] = {}
    try:
        for srow in conn.execute(
            "SELECT id, name, working_dir, provider_name FROM sessions ORDER BY created_at ASC"
        ).fetchall():
            sid = str(srow["id"])
            drafts[sid] = _DraftSession(
                raw_session_id=sid,
                harness_id="goose",
                adapter="goose_sqlite",
                source_path=str(path),
                title=str(srow["name"] or ""),
                workspace_hint=str(srow["working_dir"] or ""),
                model_hint=str(srow["provider_name"] or ""),
            )
        for mrow in conn.execute(
            "SELECT session_id, role, content_json, created_timestamp, tokens FROM messages ORDER BY id ASC"
        ).fetchall():
            sid = str(mrow["session_id"])
            if sid not in drafts:
                drafts[sid] = _DraftSession(
                    raw_session_id=sid,
                    harness_id="goose",
                    adapter="goose_sqlite",
                    source_path=str(path),
                )
            try:
                content = json.loads(str(mrow["content_json"]))
            except json.JSONDecodeError:
                content = str(mrow["content_json"] or "")
            text, tools = _extract_text_and_tools(content)
            role = _normalize_role(mrow["role"], role_aliases)
            drafts[sid].turns.append(
                _DraftTurn(
                    role=role,
                    text=text,
                    timestamp_utc=normalize_timestamp(mrow["created_timestamp"], grid=grid),
                    token_output=int(mrow["tokens"] or 0),
                    tool_events=tools,
                )
            )
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return list(drafts.values())


def _parse_hermes_sqlite(
    path: Path,
    role_aliases: dict[str, str],
    grid: NodeGrid,
    busy_timeout_ms: int,
) -> list[_DraftSession]:
    conn = _open_sqlite_readonly(path, busy_timeout_ms=busy_timeout_ms)
    if conn is None:
        return []
    drafts: dict[str, _DraftSession] = {}
    try:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
        has_title = "title" in cols
        has_cwd = "cwd" in cols
        has_model = "model" in cols
        query = (
            "SELECT id"
            + (", title" if has_title else ", '' AS title")
            + (", cwd" if has_cwd else ", '' AS cwd")
            + (", model" if has_model else ", '' AS model")
            + " FROM sessions"
        )
        for srow in conn.execute(query).fetchall():
            sid = str(srow["id"])
            drafts[sid] = _DraftSession(
                raw_session_id=sid,
                harness_id="hermes",
                adapter="hermes_sqlite",
                source_path=str(path),
                title=str(srow["title"] or ""),
                workspace_hint=str(srow["cwd"] or ""),
                model_hint=str(srow["model"] or ""),
            )
        msg_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
        has_tool_name = "tool_name" in msg_cols
        has_tool_calls = "tool_calls" in msg_cols
        has_ts = "timestamp" in msg_cols
        mquery = (
            "SELECT session_id, role, content"
            + (", tool_name" if has_tool_name else ", '' AS tool_name")
            + (", tool_calls" if has_tool_calls else ", '' AS tool_calls")
            + (", timestamp" if has_ts else ", '' AS timestamp")
            + " FROM messages ORDER BY id ASC"
        )
        for mrow in conn.execute(mquery).fetchall():
            sid = str(mrow["session_id"])
            if sid not in drafts:
                drafts[sid] = _DraftSession(
                    raw_session_id=sid,
                    harness_id="hermes",
                    adapter="hermes_sqlite",
                    source_path=str(path),
                )
            role = _normalize_role(mrow["role"], role_aliases)
            tools: list[ToolEvent] = []
            if mrow["tool_name"]:
                tools.append(ToolEvent(tool_name=str(mrow["tool_name"]), status="invoked"))
            if mrow["tool_calls"]:
                try:
                    parsed_calls = json.loads(str(mrow["tool_calls"]))
                    if isinstance(parsed_calls, list):
                        for item in parsed_calls:
                            if isinstance(item, dict):
                                fn = item.get("function") if isinstance(item.get("function"), dict) else {}
                                name = str(fn.get("name") or item.get("name") or "tool")
                                tools.append(ToolEvent(tool_name=name, status="invoked"))
                except json.JSONDecodeError:
                    pass
            drafts[sid].turns.append(
                _DraftTurn(
                    role=role,
                    text=str(mrow["content"] or ""),
                    timestamp_utc=normalize_timestamp(mrow["timestamp"], grid=grid),
                    tool_events=tools,
                )
            )
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return list(drafts.values())


def _parse_pi_or_openclaw_jsonl(
    path: Path,
    harness_id: str,
    adapter: str,
    role_aliases: dict[str, str],
    grid: NodeGrid,
) -> list[_DraftSession]:
    draft = _DraftSession(
        raw_session_id=path.stem,
        harness_id=harness_id,
        adapter=adapter,
        source_path=str(path),
    )
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            rec_type = str(obj.get("type", ""))
            if rec_type == "session":
                draft.raw_session_id = str(obj.get("id") or draft.raw_session_id)
                draft.workspace_hint = str(obj.get("cwd") or draft.workspace_hint)
            elif rec_type == "model_change":
                draft.model_hint = str(obj.get("modelId") or draft.model_hint)
            elif rec_type == "message" and isinstance(obj.get("message"), dict):
                msg = obj["message"]
                role = _normalize_role(msg.get("role"), role_aliases)
                text, tools = _extract_text_and_tools(msg.get("content"))
                if msg.get("toolName"):
                    tools.append(
                        ToolEvent(
                            tool_name=str(msg["toolName"]),
                            status="completed",
                            call_id=str(msg.get("toolCallId") or ""),
                        )
                    )
                draft.turns.append(
                    _DraftTurn(
                        role=role,
                        text=text,
                        timestamp_utc=normalize_timestamp(
                            msg.get("timestamp") or obj.get("timestamp"),
                            grid=grid,
                        ),
                        model=str(msg.get("model") or draft.model_hint),
                        tool_events=tools,
                    )
                )
    return [draft]


def _parse_cursor_vscdb(
    path: Path,
    role_aliases: dict[str, str],
    grid: NodeGrid,
    busy_timeout_ms: int,
) -> list[_DraftSession]:
    conn = _open_sqlite_readonly(path, busy_timeout_ms=busy_timeout_ms)
    if conn is None:
        return []
    drafts: list[_DraftSession] = []
    try:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "cursorDiskKV" in tables:
            bubbles: dict[str, dict[str, Any]] = {}
            for row in conn.execute(
                "SELECT key, value FROM cursorDiskKV WHERE key LIKE 'bubbleId:%'"
            ).fetchall():
                try:
                    bubbles[str(row["key"])] = json.loads(str(row["value"]))
                except json.JSONDecodeError:
                    continue
            for row in conn.execute(
                "SELECT key, value FROM cursorDiskKV WHERE key LIKE 'composerData:%'"
            ).fetchall():
                try:
                    comp = json.loads(str(row["value"]))
                except json.JSONDecodeError:
                    continue
                if not isinstance(comp, dict):
                    continue
                cid = str(comp.get("composerId") or row["key"])
                draft = _DraftSession(
                    raw_session_id=cid,
                    harness_id="cursor",
                    adapter="cursor_vscdb",
                    source_path=str(path),
                    title=str(comp.get("name") or ""),
                )
                conv = comp.get("conversation")
                if isinstance(conv, list):
                    for item in conv:
                        if not isinstance(item, dict):
                            continue
                        btype = item.get("type")
                        role = "user" if btype == 1 else "assistant"
                        draft.turns.append(
                            _DraftTurn(
                                role=role,
                                text=str(item.get("text") or ""),
                                timestamp_utc=normalize_timestamp(item.get("createdAt"), grid=grid),
                            )
                        )
                headers = comp.get("fullConversationHeadersOnly")
                if not draft.turns and isinstance(headers, list):
                    for hdr in headers:
                        if not isinstance(hdr, dict):
                            continue
                        bid = str(hdr.get("bubbleId") or "")
                        bdata = bubbles.get(f"bubbleId:{cid}:{bid}") or bubbles.get(bid)
                        if isinstance(bdata, dict):
                            btype = bdata.get("type")
                            role = "user" if btype == 1 else "assistant"
                            draft.turns.append(
                                _DraftTurn(
                                    role=role,
                                    text=str(bdata.get("text") or ""),
                                    timestamp_utc=normalize_timestamp(bdata.get("createdAt"), grid=grid),
                                )
                            )
                if draft.turns:
                    drafts.append(draft)
        if "ItemTable" in tables:
            row = conn.execute(
                "SELECT value FROM ItemTable WHERE key = 'workbench.panel.aichat.view.aichat.chatdata'"
            ).fetchone()
            if row is not None:
                try:
                    parsed = json.loads(str(row["value"]))
                    tabs = parsed.get("tabs", []) if isinstance(parsed, dict) else []
                    for idx, tab in enumerate(tabs):
                        if not isinstance(tab, dict):
                            continue
                        draft = _DraftSession(
                            raw_session_id=str(tab.get("tabId") or f"cursor_tab_{idx}"),
                            harness_id="cursor",
                            adapter="cursor_vscdb",
                            source_path=str(path),
                            title=str(tab.get("chatTitle") or ""),
                        )
                        for bubble in tab.get("bubbles", []):
                            if isinstance(bubble, dict):
                                role = _normalize_role(bubble.get("type") or bubble.get("role"), role_aliases)
                                draft.turns.append(
                                    _DraftTurn(
                                        role=role,
                                        text=str(bubble.get("text") or bubble.get("rawText") or ""),
                                    )
                                )
                        if draft.turns:
                            drafts.append(draft)
                except json.JSONDecodeError:
                    pass
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return drafts


def _walk_chatgpt_mapping(mapping: dict[str, Any], current_node: str | None) -> list[dict[str, Any]]:
    ordered: list[dict[str, Any]] = []
    if current_node and current_node in mapping:
        visited: set[str] = set()
        cursor: str | None = current_node
        while cursor and cursor in mapping and cursor not in visited:
            visited.add(cursor)
            node = mapping[cursor]
            if isinstance(node, dict):
                ordered.append(node)
                parent = node.get("parent")
                cursor = str(parent) if parent else None
            else:
                break
        ordered.reverse()
        return ordered
    for node_id in sorted(mapping.keys()):
        node = mapping[node_id]
        if isinstance(node, dict):
            ordered.append(node)
    return ordered


def _parse_chatgpt_conversations(
    payload: Any,
    source_path: str,
    role_aliases: dict[str, str],
    grid: NodeGrid,
) -> list[_DraftSession]:
    items = payload if isinstance(payload, list) else [payload]
    drafts: list[_DraftSession] = []
    for idx, conv in enumerate(items):
        if not isinstance(conv, dict) or not isinstance(conv.get("mapping"), dict):
            continue
        cid = str(conv.get("conversation_id") or conv.get("id") or f"chatgpt_{idx}")
        draft = _DraftSession(
            raw_session_id=cid,
            harness_id="chatgpt_export",
            adapter="chatgpt_export",
            source_path=source_path,
            title=str(conv.get("title") or ""),
            model_hint=str(conv.get("default_model_slug") or ""),
        )
        nodes = _walk_chatgpt_mapping(conv["mapping"], conv.get("current_node"))
        for node in nodes:
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue
            author = msg.get("author") if isinstance(msg.get("author"), dict) else {}
            role = _normalize_role(author.get("role"), role_aliases)
            if role == "system":
                continue
            meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}
            if meta.get("is_visually_hidden_from_conversation"):
                continue
            text, tools = _extract_text_and_tools(msg.get("content"))
            model_slug = str(meta.get("model_slug") or draft.model_hint)
            draft.turns.append(
                _DraftTurn(
                    role=role,
                    text=text,
                    timestamp_utc=normalize_timestamp(msg.get("create_time"), grid=grid),
                    model=model_slug,
                    tool_events=tools,
                )
            )
        drafts.append(draft)
    return drafts


def _parse_chatgpt_export(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    if path.suffix.lower() == ".zip":
        drafts: list[_DraftSession] = []
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                low = member.lower()
                if low.endswith(".json") and "conversations" in low:
                    parsed = json.loads(zf.read(member).decode("utf-8", errors="replace"))
                    drafts.extend(_parse_chatgpt_conversations(parsed, str(path), role_aliases, grid))
        return drafts
    parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    return _parse_chatgpt_conversations(parsed, str(path), role_aliases, grid)


def _parse_claude_web_conversations(
    payload: Any,
    source_path: str,
    role_aliases: dict[str, str],
    grid: NodeGrid,
) -> list[_DraftSession]:
    items = payload if isinstance(payload, list) else [payload]
    drafts: list[_DraftSession] = []
    for idx, conv in enumerate(items):
        if not isinstance(conv, dict) or not isinstance(conv.get("chat_messages"), list):
            continue
        cid = str(conv.get("uuid") or conv.get("id") or f"claude_web_{idx}")
        draft = _DraftSession(
            raw_session_id=cid,
            harness_id="claude_web_export",
            adapter="claude_web_export",
            source_path=source_path,
            title=str(conv.get("name") or ""),
        )
        for msg in conv["chat_messages"]:
            if not isinstance(msg, dict):
                continue
            role = _normalize_role(msg.get("sender") or msg.get("role"), role_aliases)
            text = str(msg.get("text") or "")
            tools: list[ToolEvent] = []
            if not text and msg.get("content") is not None:
                text, tools = _extract_text_and_tools(msg["content"])
            draft.turns.append(
                _DraftTurn(
                    role=role,
                    text=text,
                    timestamp_utc=normalize_timestamp(msg.get("created_at"), grid=grid),
                    tool_events=tools,
                )
            )
        drafts.append(draft)
    return drafts


def _parse_claude_web_export(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    if path.suffix.lower() == ".zip":
        drafts: list[_DraftSession] = []
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.lower().endswith(".json") and "conversations" in member.lower():
                    parsed = json.loads(zf.read(member).decode("utf-8", errors="replace"))
                    drafts.extend(_parse_claude_web_conversations(parsed, str(path), role_aliases, grid))
        return drafts
    parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    return _parse_claude_web_conversations(parsed, str(path), role_aliases, grid)


def _strip_html(raw: str) -> str:
    no_css = _HTML_STYLE_SCRIPT_RE.sub(" ", raw)
    spaced = _HTML_BLOCK_RE.sub("\n", no_css)
    return html.unescape(_HTML_TAG_RE.sub(" ", spaced)).strip()


def _fix_meta_mojibake(text: str) -> str:
    if not text:
        return ""
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _is_meta_excluded(member_path: str, excluded_markers: tuple[str, ...]) -> bool:
    low = member_path.lower()
    return any(marker in low for marker in excluded_markers)


def _extract_meta_post_items(obj: Any) -> list[tuple[str, Any]]:
    extracted: list[tuple[str, Any]] = []
    if isinstance(obj, list):
        for entry in obj:
            if not isinstance(entry, dict):
                continue
            ts = entry.get("timestamp") or entry.get("creation_timestamp")
            parts: list[str] = []
            if isinstance(entry.get("title"), str) and entry["title"].strip():
                parts.append(_fix_meta_mojibake(entry["title"]))
            for ditem in entry.get("data", []) if isinstance(entry.get("data"), list) else []:
                if isinstance(ditem, dict):
                    if isinstance(ditem.get("post"), str) and ditem["post"].strip():
                        parts.append(_fix_meta_mojibake(ditem["post"]))
                    cmt = ditem.get("comment")
                    if isinstance(cmt, dict) and isinstance(cmt.get("comment"), str):
                        parts.append(_fix_meta_mojibake(cmt["comment"]))
                        if not ts and cmt.get("timestamp"):
                            ts = cmt["timestamp"]
            for att in entry.get("attachments", []) if isinstance(entry.get("attachments"), list) else []:
                if not isinstance(att, dict):
                    continue
                for adata in att.get("data", []) if isinstance(att.get("data"), list) else []:
                    if not isinstance(adata, dict):
                        continue
                    ext = adata.get("external_context")
                    if isinstance(ext, dict) and ext.get("url"):
                        parts.append(str(ext["url"]))
                    med = adata.get("media")
                    if isinstance(med, dict):
                        for k in ("title", "description"):
                            if isinstance(med.get(k), str) and med[k].strip():
                                parts.append(_fix_meta_mojibake(med[k]))
            body = "\n".join(dict.fromkeys(p.strip() for p in parts if p.strip()))
            if body:
                extracted.append((body, ts))
    elif isinstance(obj, dict):
        for key in ("comments_v2", "group_posts_v2", "group_comments_v2", "posts", "groups_joined_v2"):
            if isinstance(obj.get(key), list):
                extracted.extend(_extract_meta_post_items(obj[key]))
        if isinstance(obj.get("description"), str) and obj["description"].strip():
            extracted.append(
                (_fix_meta_mojibake(obj["description"]), obj.get("last_modified_timestamp"))
            )
    return extracted


def _parse_meta_json_member(
    parsed: Any,
    *,
    member_name: str,
    source_path: str,
    grid: NodeGrid,
) -> list[_DraftSession]:
    if isinstance(parsed, dict) and isinstance(parsed.get("messages"), list):
        thread_title = _fix_meta_mojibake(str(parsed.get("title") or Path(member_name).parent.name))
        thread_id = str(parsed.get("thread_path") or member_name)
        draft = _DraftSession(
            raw_session_id=thread_id,
            harness_id="meta_export",
            adapter="meta_export",
            source_path=source_path,
            title=thread_title,
        )
        raw_msgs = list(parsed["messages"])
        raw_msgs.reverse()
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            sender = _fix_meta_mojibake(str(msg.get("sender_name") or ""))
            parts: list[str] = []
            if isinstance(msg.get("content"), str) and msg["content"].strip():
                parts.append(_fix_meta_mojibake(msg["content"]))
            share = msg.get("share")
            if isinstance(share, dict):
                if isinstance(share.get("share_text"), str) and share["share_text"].strip():
                    parts.append(_fix_meta_mojibake(share["share_text"]))
                if isinstance(share.get("link"), str) and share["link"].strip():
                    parts.append(str(share["link"]))
            body = "\n".join(parts).strip()
            if not body:
                continue
            role = "user" if sender and sender.lower() == thread_title.lower() else "assistant"
            if not thread_title or not sender:
                role = "user"
            draft.turns.append(
                _DraftTurn(
                    role=role,
                    text=body,
                    timestamp_utc=normalize_timestamp(msg.get("timestamp_ms") or msg.get("timestamp"), grid=grid),
                )
            )
        return [draft] if draft.turns else []

    post_items = _extract_meta_post_items(parsed)
    if not post_items:
        return []
    draft = _DraftSession(
        raw_session_id=member_name,
        harness_id="meta_export",
        adapter="meta_export",
        source_path=source_path,
        title=Path(member_name).stem.replace("_", " "),
    )
    for body, raw_ts in post_items:
        draft.turns.append(
            _DraftTurn(
                role="user",
                text=body,
                timestamp_utc=normalize_timestamp(raw_ts, grid=grid),
            )
        )
    return [draft]


def _parse_meta_html_member(
    raw_html: str,
    *,
    member_name: str,
    source_path: str,
    grid: NodeGrid,
) -> list[_DraftSession]:
    cleaned = _strip_html(raw_html)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    min_len = int(grid.const("min_token_length"))
    meaningful = [ln for ln in lines if len(ln) > min_len]
    if not meaningful:
        return []
    draft = _DraftSession(
        raw_session_id=member_name,
        harness_id="meta_export",
        adapter="meta_export",
        source_path=source_path,
        title=Path(member_name).stem.replace("_", " "),
    )
    draft.turns.append(_DraftTurn(role="user", text="\n".join(meaningful)))
    return [draft]


def _parse_meta_export(path: Path, grid: NodeGrid) -> list[_DraftSession]:
    registry = load_harness_registry()
    excluded = tuple(str(m).lower() for m in registry.get("meta_excluded_path_markers", []))
    allowed_folders = ("messages/", "posts/", "comments_and_reactions/", "groups/", "pages/")
    drafts: list[_DraftSession] = []

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                low = member.lower()
                if member.endswith("/") or _is_meta_excluded(low, excluded):
                    continue
                if not any(folder in low for folder in allowed_folders):
                    continue
                if low.endswith(".json"):
                    try:
                        parsed = json.loads(zf.read(member).decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    drafts.extend(
                        _parse_meta_json_member(
                            parsed,
                            member_name=member,
                            source_path=str(path),
                            grid=grid,
                        )
                    )
                elif low.endswith(".html"):
                    raw_html = zf.read(member).decode("utf-8", errors="replace")
                    drafts.extend(
                        _parse_meta_html_member(
                            raw_html,
                            member_name=member,
                            source_path=str(path),
                            grid=grid,
                        )
                    )
        return drafts

    if path.suffix.lower() == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return _parse_meta_json_member(
            parsed,
            member_name=path.name,
            source_path=str(path),
            grid=grid,
        )
    if path.suffix.lower() == ".html":
        return _parse_meta_html_member(
            path.read_text(encoding="utf-8", errors="replace"),
            member_name=path.name,
            source_path=str(path),
            grid=grid,
        )
    return []


def _parse_gemini_takeout(path: Path, grid: NodeGrid) -> list[_DraftSession]:
    payloads: list[Any] = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                low = member.lower()
                if low.endswith(".json") and ("myactivity" in low or "gemini" in low):
                    payloads.append(json.loads(zf.read(member).decode("utf-8", errors="replace")))
    else:
        payloads.append(json.loads(path.read_text(encoding="utf-8", errors="replace")))

    draft = _DraftSession(
        raw_session_id=path.stem,
        harness_id="gemini_takeout",
        adapter="gemini_takeout",
        source_path=str(path),
        title="Gemini Takeout Activity",
    )
    for payload in payloads:
        if not isinstance(payload, list):
            continue
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            ts = normalize_timestamp(entry.get("time"), grid=grid)
            title = str(entry.get("title") or "")
            if title.lower().startswith("prompted "):
                prompt_text = title[len("prompted ") :].strip()
            else:
                prompt_text = title
            if prompt_text:
                draft.turns.append(_DraftTurn(role="user", text=prompt_text, timestamp_utc=ts))
            html_items = entry.get("safeHtmlItem")
            if isinstance(html_items, list):
                resp_parts = [
                    _strip_html(str(item.get("html") or ""))
                    for item in html_items
                    if isinstance(item, dict) and item.get("html")
                ]
                resp_text = "\n".join(p for p in resp_parts if p)
                if resp_text:
                    draft.turns.append(_DraftTurn(role="assistant", text=resp_text, timestamp_utc=ts))
    return [draft]


def _parse_gemini_cli_json(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(obj, dict):
        return []
    draft = _DraftSession(
        raw_session_id=str(obj.get("sessionId") or path.stem),
        harness_id="gemini_cli",
        adapter="gemini_cli_json",
        source_path=str(path),
    )
    for msg in obj.get("messages", []):
        if not isinstance(msg, dict):
            continue
        role = _normalize_role(msg.get("type") or msg.get("role"), role_aliases)
        text, tools = _extract_text_and_tools(msg.get("content"))
        draft.turns.append(
            _DraftTurn(
                role=role,
                text=text,
                timestamp_utc=normalize_timestamp(msg.get("timestamp"), grid=grid),
                model=str(msg.get("model") or ""),
                tool_events=tools,
            )
        )
    return [draft]


def _parse_cline_json(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(parsed, list):
        return []
    draft = _DraftSession(
        raw_session_id=path.parent.name or path.stem,
        harness_id="cline",
        adapter="cline_json",
        source_path=str(path),
    )
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if "role" in item:
            role = _normalize_role(item.get("role"), role_aliases)
            text, tools = _extract_text_and_tools(item.get("content"))
            draft.turns.append(_DraftTurn(role=role, text=text, tool_events=tools))
        elif "text" in item:
            role = "user" if item.get("say") == "user_feedback" else "assistant"
            draft.turns.append(
                _DraftTurn(
                    role=role,
                    text=str(item.get("text") or ""),
                    timestamp_utc=normalize_timestamp(item.get("ts"), grid=grid),
                )
            )
    return [draft]


def _parse_continue_json(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(obj, dict):
        return []
    draft = _DraftSession(
        raw_session_id=str(obj.get("sessionId") or path.stem),
        harness_id="continue_dev",
        adapter="continue_json",
        source_path=str(path),
        title=str(obj.get("title") or ""),
        workspace_hint=str(obj.get("workspaceDirectory") or ""),
    )
    for item in obj.get("history", []):
        if not isinstance(item, dict):
            continue
        msg = item.get("message") if isinstance(item.get("message"), dict) else item
        role = _normalize_role(msg.get("role"), role_aliases)
        text, tools = _extract_text_and_tools(msg.get("content"))
        draft.turns.append(
            _DraftTurn(
                role=role,
                text=text,
                timestamp_utc=normalize_timestamp(msg.get("timestamp"), grid=grid),
                tool_events=tools,
            )
        )
    return [draft]


def _parse_aider_markdown(path: Path, grid: NodeGrid) -> list[_DraftSession]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    drafts: list[_DraftSession] = []
    current = _DraftSession(
        raw_session_id=f"{path.stem}_0",
        harness_id="aider",
        adapter="aider_markdown",
        source_path=str(path),
    )
    cur_ts = ""
    buf_role = ""
    buf_lines: list[str] = []

    def flush_buf() -> None:
        nonlocal buf_role, buf_lines
        if buf_role and buf_lines:
            body = "\n".join(buf_lines).strip()
            if body:
                current.turns.append(_DraftTurn(role=buf_role, text=body, timestamp_utc=cur_ts))
        buf_role = ""
        buf_lines = []

    for line in lines:
        if line.startswith("# aider chat started at "):
            flush_buf()
            if current.turns:
                drafts.append(current)
            cur_ts = normalize_timestamp(line[len("# aider chat started at ") :].strip(), grid=grid)
            current = _DraftSession(
                raw_session_id=f"{path.stem}_{len(drafts)}",
                harness_id="aider",
                adapter="aider_markdown",
                source_path=str(path),
            )
            continue
        if line.startswith("#### "):
            flush_buf()
            buf_role = "user"
            buf_lines = [line[len("#### ") :]]
            continue
        if buf_role == "user" and not line.startswith("#### "):
            if line.strip() == "":
                flush_buf()
                buf_role = "assistant"
                buf_lines = []
            else:
                buf_lines.append(line)
            continue
        if not buf_role and line.strip():
            buf_role = "assistant"
        if buf_role:
            buf_lines.append(line)

    flush_buf()
    if current.turns:
        drafts.append(current)
    return drafts


def _parse_generic_jsonl_lines(
    lines: list[str],
    *,
    source_path: str,
    default_sid: str,
    role_aliases: dict[str, str],
    grid: NodeGrid,
) -> list[_DraftSession]:
    by_sid: dict[str, _DraftSession] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        sid = str(
            obj.get("session_id")
            or obj.get("conversation_id")
            or obj.get("thread")
            or default_sid
        )
        hid = str(obj.get("harness") or obj.get("source") or "generic_export").strip().lower() or "generic_export"
        if sid not in by_sid:
            by_sid[sid] = _DraftSession(
                raw_session_id=sid,
                harness_id=hid,
                adapter="generic_transcript",
                source_path=source_path,
            )
        ts = normalize_timestamp(
            obj.get("timestamp")
            or obj.get("created_at")
            or obj.get("ts_utc")
            or obj.get("when")
            or obj.get("ts"),
            grid=grid,
        )
        if "prompt" in obj or "response" in obj:
            if obj.get("prompt"):
                by_sid[sid].turns.append(_DraftTurn(role="user", text=str(obj["prompt"]), timestamp_utc=ts))
            if obj.get("response"):
                by_sid[sid].turns.append(_DraftTurn(role="assistant", text=str(obj["response"]), timestamp_utc=ts))
        else:
            raw_role = obj.get("role")
            if raw_role is None and ("text" in obj or "body" in obj) and ("session_id" in obj or "harness" in obj):
                raw_role = "user"
            role = _normalize_role(raw_role, role_aliases)
            text, tools = _extract_text_and_tools(
                obj.get("content") or obj.get("text") or obj.get("body")
            )
            by_sid[sid].turns.append(
                _DraftTurn(role=role, text=text, timestamp_utc=ts, tool_events=tools)
            )
    return list(by_sid.values())


def _parse_generic_json_obj(
    parsed: Any,
    *,
    source_path: str,
    default_sid: str,
    role_aliases: dict[str, str],
    grid: NodeGrid,
) -> list[_DraftSession]:
    if isinstance(parsed, dict) and isinstance(parsed.get("messages"), list):
        draft = _DraftSession(
            raw_session_id=str(parsed.get("uuid") or parsed.get("id") or default_sid),
            harness_id=str(parsed.get("harness") or "generic_export"),
            adapter="generic_transcript",
            source_path=source_path,
            title=str(parsed.get("title") or ""),
        )
        for msg in parsed["messages"]:
            if isinstance(msg, dict):
                role = _normalize_role(msg.get("role") or msg.get("sender"), role_aliases)
                text, tools = _extract_text_and_tools(
                    msg.get("content") or msg.get("text") or msg.get("body")
                )
                draft.turns.append(
                    _DraftTurn(
                        role=role,
                        text=text,
                        timestamp_utc=normalize_timestamp(
                            msg.get("timestamp") or msg.get("created_at") or parsed.get("created_at"),
                            grid=grid,
                        ),
                        tool_events=tools,
                    )
                )
        return [draft]
    return []


def _parse_generic_transcript(path: Path, role_aliases: dict[str, str], grid: NodeGrid) -> list[_DraftSession]:
    suffix = path.suffix.lower()
    if suffix == ".zip":
        drafts: list[_DraftSession] = []
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                low = member.lower()
                if low.endswith(".jsonl"):
                    raw_lines = zf.read(member).decode("utf-8", errors="replace").splitlines()
                    drafts.extend(
                        _parse_generic_jsonl_lines(
                            raw_lines,
                            source_path=str(path),
                            default_sid=Path(member).stem,
                            role_aliases=role_aliases,
                            grid=grid,
                        )
                    )
                elif low.endswith(".json") and not low.endswith("manifest.json"):
                    try:
                        parsed = json.loads(zf.read(member).decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    drafts.extend(
                        _parse_generic_json_obj(
                            parsed,
                            source_path=str(path),
                            default_sid=Path(member).stem,
                            role_aliases=role_aliases,
                            grid=grid,
                        )
                    )
        return drafts

    if suffix == ".md":
        draft = _DraftSession(
            raw_session_id=path.stem,
            harness_id="generic_export",
            adapter="generic_transcript",
            source_path=str(path),
        )
        cur_role = ""
        buf: list[str] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = _MD_ROLE_RE.match(line.strip())
            if match:
                if cur_role and buf:
                    draft.turns.append(_DraftTurn(role=cur_role, text="\n".join(buf).strip()))
                cur_role = _normalize_role(match.group(1), role_aliases)
                buf = []
            else:
                buf.append(line)
        if cur_role and buf:
            draft.turns.append(_DraftTurn(role=cur_role, text="\n".join(buf).strip()))
        return [draft]

    if suffix == ".jsonl":
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return _parse_generic_jsonl_lines(
            raw_lines,
            source_path=str(path),
            default_sid=path.stem,
            role_aliases=role_aliases,
            grid=grid,
        )

    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return _parse_generic_json_obj(
            parsed,
            source_path=str(path),
            default_sid=path.stem,
            role_aliases=role_aliases,
            grid=grid,
        )
    return []


def ingest_source(
    source: DiscoveredSource,
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
    firewall: TextCanonicalizerAndFirewall | None = None,
) -> list[CanonicalSession]:
    """Parse one discovered local harness store or export archive into canonical sessions."""
    active = grid if grid is not None else load_grid()
    cell = active.resolve_cell(regime=regime)
    busy_timeout_ms = int(cell["sqlite_busy_timeout_ms"])
    fw = firewall if firewall is not None else TextCanonicalizerAndFirewall()
    registry = load_harness_registry()
    role_aliases = {str(k).lower(): str(v) for k, v in registry.get("role_aliases", {}).items()}
    path = Path(source.path)
    if not path.is_file():
        return []

    adapter = source.adapter
    if adapter == "auto":
        _hid, adapter = sniff_source_format(path)

    drafts: list[_DraftSession] = []
    try:
        if adapter == "codex_jsonl":
            drafts = _parse_codex_jsonl(path, role_aliases, active)
        elif adapter == "claude_code_jsonl":
            drafts = _parse_claude_code_jsonl(path, role_aliases, active)
        elif adapter == "opencode_sqlite":
            drafts = _parse_opencode_sqlite(path, role_aliases, active, busy_timeout_ms)
        elif adapter == "antigravity_jsonl":
            drafts = _parse_antigravity_jsonl(path, role_aliases, active)
        elif adapter == "gemini_cli_json":
            drafts = _parse_gemini_cli_json(path, role_aliases, active)
        elif adapter == "goose_sqlite":
            drafts = _parse_goose_sqlite(path, role_aliases, active, busy_timeout_ms)
        elif adapter == "hermes_sqlite":
            drafts = _parse_hermes_sqlite(path, role_aliases, active, busy_timeout_ms)
        elif adapter == "pi_jsonl":
            drafts = _parse_pi_or_openclaw_jsonl(path, "pi_agent", adapter, role_aliases, active)
        elif adapter == "openclaw_jsonl":
            drafts = _parse_pi_or_openclaw_jsonl(path, "openclaw", adapter, role_aliases, active)
        elif adapter == "cursor_vscdb":
            drafts = _parse_cursor_vscdb(path, role_aliases, active, busy_timeout_ms)
        elif adapter == "cline_json":
            drafts = _parse_cline_json(path, role_aliases, active)
        elif adapter == "continue_json":
            drafts = _parse_continue_json(path, role_aliases, active)
        elif adapter == "aider_markdown":
            drafts = _parse_aider_markdown(path, active)
        elif adapter == "chatgpt_export":
            drafts = _parse_chatgpt_export(path, role_aliases, active)
        elif adapter == "claude_web_export":
            drafts = _parse_claude_web_export(path, role_aliases, active)
        elif adapter == "gemini_takeout":
            drafts = _parse_gemini_takeout(path, active)
        elif adapter == "meta_export":
            drafts = _parse_meta_export(path, active)
        elif adapter == "document_dossier":
            from .document_adapters import document_record_to_session, extract_document_record

            doc_rec = extract_document_record(path, grid=active, regime=regime, firewall=fw)
            if doc_rec is None:
                return []
            doc_session = document_record_to_session(doc_rec, grid=active, regime=regime)
            return [doc_session] if doc_session is not None else []
        else:
            drafts = _parse_generic_transcript(path, role_aliases, active)
    except (OSError, json.JSONDecodeError, zipfile.BadZipFile, sqlite3.Error):
        return []

    return _finalize_sessions(drafts, firewall=fw, grid=active, cell=cell)


def ingest_sources(
    sources: list[DiscoveredSource],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[CanonicalSession]:
    """Ingest and deduplicate canonical sessions across all discovered sources."""
    active = grid if grid is not None else load_grid()
    fw = TextCanonicalizerAndFirewall()
    deduped: dict[str, CanonicalSession] = {}
    for src in sources:
        for session in ingest_source(src, grid=active, regime=regime, firewall=fw):
            existing = deduped.get(session.session_id)
            if existing is None or len(session.turns) > len(existing.turns):
                deduped[session.session_id] = session
    return sorted(deduped.values(), key=lambda s: (s.started_utc, s.session_id))
