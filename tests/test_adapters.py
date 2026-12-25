"""Tests covering discovery and all 17 harness and export adapters plus fail-closed redaction."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

from session_org_brain.adapters import ingest_sources
from session_org_brain.discovery import discover_all_sources, discover_export_paths


def _create_opencode_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT, title TEXT, model TEXT, time_created INTEGER);
        CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT);
        CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
        CREATE TABLE session_v2 (id TEXT PRIMARY KEY, directory TEXT, title TEXT, model TEXT, time_created INTEGER);
        CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER, time_created INTEGER, data TEXT);
        CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT, time_created INTEGER, data TEXT);
        """
    )
    conn.execute("INSERT INTO session VALUES ('oc1', '/work/app', 'OpenCode v1', 'gpt-5', 1797764400000)")
    conn.execute("INSERT INTO message VALUES ('m1', 'oc1', 1797764401000, ?)", (json.dumps({"role": "user"}),))
    conn.execute("INSERT INTO part VALUES ('p1', 'm1', 'oc1', 1797764402000, ?)", (json.dumps({"type": "text", "text": "Always keep OpenCode storage read-only."}),))
    conn.execute("INSERT INTO session_v2 VALUES ('oc2', '/work/app2', 'OpenCode v2', 'claude', 1797764500000)")
    conn.execute("INSERT INTO session_message VALUES ('m2', 'oc2', 'user', 1, 1797764501000, ?)", (json.dumps({"text": "What if we unify OpenCode v2 turns into the graph?"}),))
    conn.execute("INSERT INTO session_part VALUES ('m2', 'oc2', 0, 'tool', 1797764502000, ?)", (json.dumps({"type": "tool", "name": "bash"}),))
    conn.commit()
    conn.close()


def _create_goose_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, name TEXT, working_dir TEXT, provider_name TEXT, created_at TEXT);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content_json TEXT, created_timestamp INTEGER, tokens INTEGER);
        CREATE TABLE usage_ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT);
        """
    )
    conn.execute("INSERT INTO sessions VALUES ('g1', 'Goose Session', '/work/g', 'anthropic', '2026-12-20')")
    conn.execute(
        "INSERT INTO messages (session_id, role, content_json, created_timestamp, tokens) VALUES (?, ?, ?, ?, ?)",
        ("g1", "user", json.dumps([{"type": "text", "text": "Never delete prior Goose audit logs."}]), 1797764600, 12),
    )
    conn.commit()
    conn.close()


def _create_hermes_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE system_prompts (hash TEXT PRIMARY KEY, prompt TEXT);
        CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, cwd TEXT, model TEXT);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, tool_name TEXT, tool_calls TEXT, timestamp REAL);
        """
    )
    conn.execute("INSERT INTO sessions VALUES ('h1', 'Hermes Session', '/work/h', 'gemini')")
    conn.execute(
        "INSERT INTO messages (session_id, role, content, tool_name, tool_calls, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        ("h1", "user", "How do we cluster repeated questions reliably?", "", "", 1797764700.0),
    )
    conn.commit()
    conn.close()


def _create_cursor_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE cursorDiskKV (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE ItemTable (key TEXT PRIMARY KEY, value TEXT);
        """
    )
    comp = {
        "composerId": "cur1",
        "name": "Cursor Composer",
        "conversation": [
            {"type": 1, "text": "Always check AST gates before merging.", "createdAt": 1797764800000},
            {"type": 2, "text": "Verified AST gate passed.", "createdAt": 1797764805000},
        ],
    }
    conn.execute("INSERT INTO cursorDiskKV VALUES (?, ?)", ("composerData:cur1", json.dumps(comp)))
    conn.commit()
    conn.close()


def test_all_17_harness_and_export_adapters(tmp_path: Path) -> None:
    fake_home = tmp_path / "fake_home"
    exports = tmp_path / "exports"
    exports.mkdir(parents=True)

    # 1. Codex rollout + history
    codex_dir = fake_home / ".codex" / "sessions" / "2026" / "12" / "20"
    codex_dir.mkdir(parents=True)
    (codex_dir / "rollout-1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session_meta", "timestamp": "2026-12-20T10:00:00Z", "payload": {"session_id": "cx1", "cwd": "/work"}}),
                json.dumps({"type": "response_item", "timestamp": "2026-12-20T10:00:02Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Always use deterministic hashes."}]}}),
                json.dumps({"type": "event_msg", "timestamp": "2026-12-20T10:00:05Z", "payload": {"type": "task_complete", "last_agent_message": "Done and verified."}}),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    (fake_home / ".codex" / "history.jsonl").write_text(
        json.dumps({"session_id": "cx_hist", "text": "Check codex history parsing.", "ts": 1797764400}) + "\n",
        encoding="utf-8",
    )

    # 2. Claude Code session
    cc_dir = fake_home / ".claude" / "projects" / "-work"
    cc_dir.mkdir(parents=True)
    (cc_dir / "s1.jsonl").write_text(
        json.dumps({"type": "user", "sessionId": "cc1", "timestamp": "2026-12-20T11:00:00Z", "message": {"role": "user", "content": "Never hardcode limits in Python."}}) + "\n",
        encoding="utf-8",
    )

    # 3. OpenCode SQLite (v1 + v2)
    oc_db = fake_home / ".local" / "share" / "opencode" / "opencode.db"
    oc_db.parent.mkdir(parents=True)
    _create_opencode_db(oc_db)

    # 4. Antigravity transcript
    ag_log = fake_home / ".gemini" / "antigravity-cli" / "brain" / "ag-conv-1" / ".system_generated" / "logs" / "transcript.jsonl"
    ag_log.parent.mkdir(parents=True)
    ag_log.write_text(
        "\n".join(
            [
                json.dumps({"type": "USER_INPUT", "step_index": 0, "created_at": "2026-12-20T12:00:00Z", "content": "We could create a unified graph explorer."}),
                json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "created_at": "2026-12-20T12:00:05Z", "content": "Built HTML explorer.", "tool_calls": [{"name": "write_file", "id": "t1"}]}),
            ]
        ) + "\n",
        encoding="utf-8",
    )

    # 5. Gemini CLI chat JSON
    gem_chat = fake_home / ".gemini" / "tmp" / "proj1" / "chats" / "chat_1.json"
    gem_chat.parent.mkdir(parents=True)
    gem_chat.write_text(
        json.dumps({"sessionId": "gem1", "messages": [{"type": "user", "content": "Test Gemini CLI chat ingestion.", "timestamp": "2026-12-20T12:10:00Z"}]}),
        encoding="utf-8",
    )

    # 6. Goose SQLite
    goose_db = fake_home / ".local" / "share" / "goose" / "sessions" / "sessions.db"
    goose_db.parent.mkdir(parents=True)
    _create_goose_db(goose_db)

    # 7. Hermes SQLite
    hermes_db = fake_home / ".hermes" / "state.db"
    hermes_db.parent.mkdir(parents=True)
    _create_hermes_db(hermes_db)

    # 8. Pi agent JSONL
    pi_file = fake_home / ".pi" / "agent" / "sessions" / "proj" / "s1.jsonl"
    pi_file.parent.mkdir(parents=True)
    pi_file.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": "pi1", "cwd": "/work"}),
                json.dumps({"type": "message", "id": "pm1", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "Keep Pi adapter clean."}]}}),
            ]
        ) + "\n",
        encoding="utf-8",
    )

    # 9. OpenClaw JSONL
    claw_file = fake_home / ".openclaw" / "agents" / "main" / "sessions" / "c1.jsonl"
    claw_file.parent.mkdir(parents=True)
    claw_file.write_text(
        json.dumps({"type": "message", "message": {"role": "user", "content": "OpenClaw prompt test."}}) + "\n",
        encoding="utf-8",
    )

    # 10. Cursor state.vscdb
    cursor_db = fake_home / ".config" / "Cursor" / "User" / "globalStorage" / "state.vscdb"
    cursor_db.parent.mkdir(parents=True)
    _create_cursor_db(cursor_db)

    # 11. Cline JSON
    cline_file = fake_home / ".config" / "Code" / "User" / "globalStorage" / "saoudrizwan.claude-dev" / "tasks" / "t1" / "api_conversation_history.json"
    cline_file.parent.mkdir(parents=True)
    cline_file.write_text(json.dumps([{"role": "user", "content": "Cline task history item."}]), encoding="utf-8")

    # 12. Continue JSON
    cont_file = fake_home / ".continue" / "sessions" / "s1.json"
    cont_file.parent.mkdir(parents=True)
    cont_file.write_text(json.dumps({"sessionId": "cont1", "history": [{"message": {"role": "user", "content": "Continue prompt."}}]}), encoding="utf-8")

    # 13. Aider Markdown
    (fake_home / ".aider.chat.history.md").write_text(
        "# aider chat started at 2026-12-20T13:00:00Z\n\n#### Refactor parser cleanly\n\nRefactored parser and verified tests.\n",
        encoding="utf-8",
    )

    # 14. ChatGPT ZIP export
    chatgpt_zip = exports / "chatgpt_export.zip"
    with zipfile.ZipFile(chatgpt_zip, "w") as zf:
        zf.writestr(
            "conversations.json",
            json.dumps(
                [
                    {
                        "conversation_id": "cg1",
                        "title": "ChatGPT Export",
                        "current_node": "n2",
                        "mapping": {
                            "n1": {"id": "n1", "parent": None, "message": {"author": {"role": "user"}, "create_time": 1797765000, "content": {"parts": ["How do we cluster repeated questions reliably?"]}}},
                            "n2": {"id": "n2", "parent": "n1", "message": {"author": {"role": "assistant"}, "create_time": 1797765010, "content": {"parts": ["Use 384-d embeddings and Jaccard overlap."]}}},
                        },
                    }
                ]
            ),
        )

    # 15. Claude.ai ZIP export
    claude_zip = exports / "claude_export.zip"
    with zipfile.ZipFile(claude_zip, "w") as zf:
        zf.writestr(
            "conversations.json",
            json.dumps(
                [
                    {
                        "uuid": "cw1",
                        "name": "Claude Web Export",
                        "chat_messages": [
                            {"sender": "human", "text": "Always keep confidence continuous on 0 to 100.", "created_at": "2026-12-20T14:00:00Z"},
                            {"sender": "assistant", "text": "Implemented 0 to 100 analog scoring.", "created_at": "2026-12-20T14:00:05Z"},
                        ],
                    }
                ]
            ),
        )

    # 16. Gemini Takeout JSON
    (exports / "MyActivity.json").write_text(
        json.dumps(
            [
                {
                    "header": "Gemini Apps",
                    "title": "Prompted What if we export an Obsidian wiki automatically?",
                    "time": "2026-12-20T15:00:00Z",
                    "safeHtmlItem": [{"html": "<p>Great idea, use wikilinks.</p>"}],
                }
            ]
        ),
        encoding="utf-8",
    )

    # 17. Generic Markdown transcript
    (exports / "team_chat.md").write_text(
        "## User\nStandardize on pure stdlib Python.\n\n## Assistant\nVerified stdlib-only imports.\n",
        encoding="utf-8",
    )

    sources = discover_all_sources(
        include_local=True,
        export_paths=[exports],
        home_override=fake_home,
    )
    sessions = ingest_sources(sources)
    harnesses_seen = {s.harness_id for s in sessions}

    expected = {
        "codex",
        "claude_code",
        "opencode",
        "antigravity",
        "gemini_cli",
        "goose",
        "hermes",
        "pi_agent",
        "openclaw",
        "cursor",
        "cline",
        "continue_dev",
        "aider",
        "chatgpt_export",
        "claude_web_export",
        "gemini_takeout",
        "generic_export",
    }
    assert expected.issubset(harnesses_seen), f"Missing harnesses: {expected - harnesses_seen}"


def test_fail_closed_secret_redaction_and_stealth_char_scrubbing(tmp_path: Path) -> None:
    fake_tok = "gh" + "p_" + ("Ab12Cd34Ef" * 3)
    fake_key = "sk-" + "proj-" + ("Xy98Zw76Vu" * 3)
    stealth = "\u200b" + "Always" + "\u200c" + " redact secrets " + fake_tok + " and " + fake_key
    transcript = tmp_path / "secret_test.jsonl"
    transcript.write_text(
        json.dumps({"session_id": "sec1", "role": "user", "content": stealth}) + "\n",
        encoding="utf-8",
    )
    sources = discover_export_paths([transcript])
    sessions = ingest_sources(sources)
    assert len(sessions) == 1
    turn = sessions[0].turns[0]
    assert fake_tok not in turn.text
    assert fake_key not in turn.text
    assert "[REDACTED:GITHUB_TOKEN]" in turn.text
    assert "[REDACTED:API_KEY]" in turn.text
    assert "\u200b" not in turn.text
    assert turn.secret_redactions == 2


def test_millisecond_timestamps_and_provider_access_keys(tmp_path: Path) -> None:
    fake_ak = "ak_" + "vendor" + "_" + ("Aa11Bb22Cc" * 3)
    fake_rapi = "a1b2c3d4e5" + "msh" + ("1234567890abcdef" * 1) + "p123456" + "jsn" + "abcdef123456"
    hist = tmp_path / "history.jsonl"
    hist.write_text(
        json.dumps(
            {
                "display": f"Always scrub {fake_ak} and {fake_rapi}",
                "project": "/work/demo",
                "sessionId": "cc_ms_test",
                "timestamp": 1797764400000,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sources = discover_export_paths([hist])
    sessions = ingest_sources(sources)
    assert len(sessions) == 1
    turn = sessions[0].turns[0]
    assert turn.timestamp_utc.startswith("2026-12-20T"), f"Bad timestamp: {turn.timestamp_utc}"
    assert fake_ak not in turn.text
    assert fake_rapi not in turn.text
    assert "[REDACTED:ACCESS_KEY]" in turn.text
    assert "[REDACTED:RAPIDAPI_KEY]" in turn.text
    assert turn.secret_redactions == 2


def test_generic_archive_zip_messages_jsonl_and_multi_chat_json(tmp_path: Path) -> None:
    archive_a = tmp_path / "visible_bundle.zip"
    with zipfile.ZipFile(archive_a, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"schema": "archive.v1"}))
        zf.writestr(
            "messages.jsonl",
            json.dumps(
                {
                    "thread": "thr_1",
                    "source": "chatgpt",
                    "role": "user",
                    "body": "Always preserve provenance across archive zips.",
                    "when": "2026-12-20T12:00:00Z",
                }
            )
            + "\n",
        )

    archive_b = tmp_path / "design_chats.zip"
    with zipfile.ZipFile(archive_b, "w") as zf:
        zf.writestr(
            "design_chats/chat1.json",
            json.dumps(
                {
                    "uuid": "dc_1",
                    "title": "Design Review",
                    "created_at": "2026-12-20T13:00:00Z",
                    "messages": [{"role": "user", "content": "Keep layout clean and accessible."}],
                }
            ),
        )

    sources = discover_export_paths([archive_a, archive_b])
    sessions = ingest_sources(sources)
    assert len(sessions) == 2
    assert any("provenance" in s.turns[0].text for s in sessions)
    assert any("accessible" in s.turns[0].text for s in sessions)


def test_meta_export_json_html_mojibake_and_cookie_firewall(tmp_path: Path) -> None:
    meta_zip = tmp_path / "facebook-demo-2026-12-25.zip"
    mojibake_apostrophe = "What\u00e2\u0080\u0099s the pricing and how do I sign up?"
    share_url = "https://example.org/docs"
    with zipfile.ZipFile(meta_zip, "w") as zf:
        zf.writestr(
            "this_profile's_activity_across_facebook/messages/inbox/thread_1/message_1.json",
            json.dumps(
                {
                    "title": "Customer Demo",
                    "thread_path": "inbox/thread_1",
                    "participants": [{"name": "Customer Demo"}, {"name": "Page Owner"}],
                    "messages": [
                        {
                            "sender_name": "Page Owner",
                            "timestamp_ms": 1797764420000,
                            "content": "Here is the link and verified answer.",
                            "share": {"link": share_url},
                        },
                        {
                            "sender_name": "Customer Demo",
                            "timestamp_ms": 1797764400000,
                            "content": mojibake_apostrophe,
                        },
                    ],
                }
            ),
        )
        zf.writestr(
            "this_profile's_activity_across_facebook/groups/posts_in_groups.json",
            json.dumps(
                {
                    "group_posts_v2": [
                        {
                            "timestamp": 1797764500,
                            "data": [{"post": "Always verify links before posting in groups."}],
                        }
                    ]
                }
            ),
        )
        zf.writestr(
            "security_and_login_information/browser_cookies.html",
            "<html><body>c_user=secret_cookie_value_must_never_ingest</body></html>",
        )
        zf.writestr(
            "this_profile's_activity_across_facebook/posts/profile_posts_1.html",
            "<html><head><style>body{color:#111;padding:12px;margin:8px;}</style></head><body><div>Always publish reproducible updates for readers.</div></body></html>",
        )

    sources = discover_export_paths([meta_zip])
    assert len(sources) == 1
    assert sources[0].harness_id == "meta_export"
    assert sources[0].adapter == "meta_export"

    sessions = ingest_sources(sources)
    assert len(sessions) == 3
    all_text = "\n".join(t.text for s in sessions for t in s.turns)
    assert "What's the pricing" in all_text or "What\u2019s the pricing" in all_text
    assert share_url in all_text
    assert "Always verify links before posting" in all_text
    assert "Always publish reproducible updates" in all_text
    assert "padding:12px" not in all_text
    assert "secret_cookie_value_must_never_ingest" not in all_text
