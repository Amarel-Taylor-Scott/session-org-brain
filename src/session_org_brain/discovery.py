"""Bounded auto-discovery of local coding agent harnesses and exported conversation archives."""

from __future__ import annotations

import json
import os
import sqlite3
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .canonical import normalize_timestamp, short_id
from .grid_runtime import NodeGrid, load_grid, load_json_config
from .models import DiscoveredSource

_REGISTRY_FILENAME = "harness_registry.json"
_PEEK_KEY_CHATGPT = "mapping"
_PEEK_KEY_CLAUDE_WEB = "chat_messages"


def load_harness_registry() -> dict[str, Any]:
    """Load declarative harness discovery paths and adapter specs."""
    return load_json_config(_REGISTRY_FILENAME)


def _expand_path(raw_path: str, home_override: Path | None) -> Path:
    if home_override is not None and raw_path.startswith("~/"):
        rel = raw_path[len("~/") :]
        return (home_override / rel).resolve()
    return Path(os.path.expandvars(os.path.expanduser(raw_path))).resolve()


_SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3", ".vscdb"}


def _within_size_limit(path: Path, *, max_file_bytes: int, allow_unbounded_sqlite: bool) -> bool:
    if allow_unbounded_sqlite and path.suffix.lower() in _SQLITE_EXTENSIONS:
        return True
    try:
        return path.stat().st_size <= max_file_bytes
    except OSError:
        return False


def _bounded_walk_files(
    root: Path,
    *,
    max_depth: int,
    skip_dirs: set[str],
    max_file_bytes: int,
    allow_unbounded_sqlite: bool,
) -> list[Path]:
    found: list[Path] = []
    if not root.exists():
        return found
    if root.is_file():
        if _within_size_limit(
            root,
            max_file_bytes=max_file_bytes,
            allow_unbounded_sqlite=allow_unbounded_sqlite,
        ):
            found.append(root)
        return found

    root_depth = len(root.parts)
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_path = Path(current)
        depth = len(cur_path.parts) - root_depth
        dirnames[:] = sorted(
            d for d in dirnames if d not in skip_dirs and not d.startswith(".git")
        )
        if depth >= max_depth:
            dirnames[:] = []
        for fname in sorted(filenames):
            candidate = cur_path / fname
            try:
                if candidate.is_file() and _within_size_limit(
                    candidate,
                    max_file_bytes=max_file_bytes,
                    allow_unbounded_sqlite=allow_unbounded_sqlite,
                ):
                    found.append(candidate)
            except OSError:
                continue
    return found


def _matches_any_glob(path: Path, root: Path, globs: list[str]) -> bool:
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError:
        rel = path.name
    for pattern in globs:
        if path.match(pattern):
            return True
        if pattern == path.name or pattern == rel:
            return True
        if pattern.startswith("**/") and path.match(pattern[len("**/") :]):
            return True
    return False


def _sniff_sqlite_adapter(path: Path) -> tuple[str, str]:
    encoded = quote(str(path), safe="/:")
    tables: set[str] = set()
    for suffix in ("?mode=ro", "?mode=ro&immutable=1"):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(f"file:{encoded}{suffix}", uri=True)
            rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            tables = {str(r[0]) for r in rows}
            break
        except sqlite3.Error:
            continue
        finally:
            if conn is not None:
                conn.close()
    if {"session", "message", "part"}.issubset(tables) or {
        "session_v2",
        "session_message",
    }.issubset(tables):
        return ("opencode", "opencode_sqlite")
    if {"cursorDiskKV"}.intersection(tables) or {"ItemTable"}.intersection(tables):
        return ("cursor", "cursor_vscdb")
    if {"sessions", "messages", "usage_ledger"}.issubset(tables):
        return ("goose", "goose_sqlite")
    if {"sessions", "messages", "system_prompts"}.issubset(tables):
        return ("hermes", "hermes_sqlite")
    if {"conversation_summaries"}.issubset(tables):
        return ("antigravity", "antigravity_sqlite")
    if {"sessions", "messages"}.issubset(tables):
        return ("hermes", "hermes_sqlite")
    return ("generic_export", "generic_transcript")


def _sniff_json_object(obj: Any) -> tuple[str, str]:
    if isinstance(obj, list) and obj:
        first = obj[0]
        if isinstance(first, dict):
            if _PEEK_KEY_CHATGPT in first and ("title" in first or "create_time" in first):
                return ("chatgpt_export", "chatgpt_export")
            if _PEEK_KEY_CLAUDE_WEB in first:
                return ("claude_web_export", "claude_web_export")
            if "header" in first and "time" in first and (
                "safeHtmlItem" in first or "products" in first
            ):
                return ("gemini_takeout", "gemini_takeout")
            if "role" in first and ("content" in first or "text" in first):
                return ("cline", "cline_json")
            if "say" in first or "ask" in first:
                return ("cline", "cline_json")
    if isinstance(obj, dict):
        if _PEEK_KEY_CHATGPT in obj:
            return ("chatgpt_export", "chatgpt_export")
        if _PEEK_KEY_CLAUDE_WEB in obj:
            return ("claude_web_export", "claude_web_export")
        if (
            ("participants" in obj and "messages" in obj and "thread_path" in obj)
            or "comments_v2" in obj
            or "group_posts_v2" in obj
            or "group_comments_v2" in obj
        ):
            return ("meta_export", "meta_export")
        if "history" in obj and isinstance(obj["history"], list):
            return ("continue_dev", "continue_json")
        if "messages" in obj and isinstance(obj["messages"], list):
            if "sessionId" in obj or "projectHash" in obj:
                return ("gemini_cli", "gemini_cli_json")
            return ("generic_export", "generic_transcript")
    return ("generic_export", "generic_transcript")


def _sniff_jsonl_line(obj: Any) -> tuple[str, str]:
    if not isinstance(obj, dict):
        return ("generic_export", "generic_transcript")
    rec_type = str(obj.get("type", ""))
    if rec_type in {"session_meta", "turn_context", "response_item", "event_msg"}:
        return ("codex", "codex_jsonl")
    if "session_id" in obj and "ts" in obj and "text" in obj:
        return ("codex", "codex_jsonl")
    if "sessionId" in obj and ("message" in obj or "display" in obj or rec_type in {"user", "assistant", "session-owner"}):
        return ("claude_code", "claude_code_jsonl")
    if rec_type in {"USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE", "GENERIC"} and "step_index" in obj:
        return ("antigravity", "antigravity_jsonl")
    if "conversationId" in obj and "display" in obj:
        return ("antigravity", "antigravity_jsonl")
    if rec_type in {"session", "model_change", "thinking_level_change", "message"} and (
        "parentId" in obj or "cwd" in obj
    ):
        return ("pi_agent", "pi_jsonl")
    return ("generic_export", "generic_transcript")


def sniff_source_format(path: Path) -> tuple[str, str]:
    """Deterministically detect (harness_id, adapter) for an arbitrary export or session file."""
    from .document_adapters import sniff_document_kind

    suffix = path.suffix.lower()
    name_lower = path.name.lower()
    if suffix in {".pdf", ".docx", ".pptx", ".txt"}:
        return ("document_dossier", "document_dossier")
    if suffix == "" and sniff_document_kind(path) in {"pdf", "docx", "pptx"}:
        return ("document_dossier", "document_dossier")
    if suffix in {".db", ".sqlite", ".sqlite3", ".vscdb"}:
        return _sniff_sqlite_adapter(path)
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = sorted(zf.namelist())
                for member in names:
                    low = member.lower()
                    if (
                        "activity_across_facebook/" in low
                        or "your_facebook_activity/" in low
                        or "messages/inbox/" in low
                        or "posts/profile_posts" in low
                        or "posts/your_posts" in low
                    ):
                        return ("meta_export", "meta_export")
                for member in names:
                    low = member.lower()
                    if low.endswith(".json") and "conversations" in low:
                        raw = zf.read(member).decode("utf-8", errors="replace")
                        parsed = json.loads(raw)
                        return _sniff_json_object(parsed)
                    if low.endswith(".json") and ("myactivity" in low or "gemini" in low):
                        return ("gemini_takeout", "gemini_takeout")
                for member in names:
                    low = member.lower()
                    if low.endswith(".jsonl") or low.endswith(".json"):
                        return ("generic_export", "generic_transcript")
        except (OSError, zipfile.BadZipFile, json.JSONDecodeError):
            return ("generic_export", "generic_transcript")
        return ("generic_export", "generic_transcript")
    if suffix == ".md":
        if "aider" in name_lower:
            return ("aider", "aider_markdown")
        try:
            head = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in head:
                if line.startswith("# aider chat started at"):
                    return ("aider", "aider_markdown")
                if line.strip():
                    break
        except OSError:
            pass
        return ("generic_export", "generic_transcript")
    if suffix == ".jsonl":
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    parsed = json.loads(stripped)
                    return _sniff_jsonl_line(parsed)
        except (OSError, json.JSONDecodeError):
            return ("generic_export", "generic_transcript")
    if suffix == ".json":
        try:
            parsed = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            return _sniff_json_object(parsed)
        except (OSError, json.JSONDecodeError):
            return ("generic_export", "generic_transcript")
    return ("generic_export", "generic_transcript")


def _make_source(
    path: Path,
    harness_id: str,
    adapter: str,
    kind: str,
    grid: NodeGrid,
) -> DiscoveredSource:
    stat = path.stat()
    resolved = str(path.resolve())
    return DiscoveredSource(
        source_id=f"src_{short_id(f'{harness_id}|{adapter}|{resolved}', grid=grid)}",
        harness_id=harness_id,
        adapter=adapter,
        kind=kind,
        path=resolved,
        size_bytes=int(stat.st_size),
        modified_utc=normalize_timestamp(stat.st_mtime, grid=grid),
    )


def discover_local_harnesses(
    *,
    harnesses: list[str] | None = None,
    home_override: Path | None = None,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[DiscoveredSource]:
    """Discover local coding agent and AI harness sessions using bounded traversal."""
    active = grid if grid is not None else load_grid()
    cell = active.resolve_cell(regime=regime)
    max_depth = int(cell["max_discovery_depth"])
    max_bytes = int(cell["max_file_bytes"])
    allow_unbounded_sqlite = bool(cell["allow_unbounded_sqlite_stores"])
    skip_dirs = set(active.const("skip_dir_names"))
    registry = load_harness_registry()
    selected = set(harnesses) if harnesses else None

    seen_paths: set[str] = set()
    sources: list[DiscoveredSource] = []

    entries = sorted(registry.get("harnesses", []), key=lambda item: int(item.get("priority", 0)))
    for entry in entries:
        if entry.get("kind") != "local_harness":
            continue
        harness_id = str(entry["harness_id"])
        if selected is not None and harness_id not in selected:
            continue
        adapter = str(entry["adapter"])
        globs = [str(g) for g in entry.get("globs", [])]

        candidate_roots: list[Path] = []
        for env_key in entry.get("env_roots", []):
            env_val = os.environ.get(str(env_key))
            if env_val:
                candidate_roots.append(Path(env_val).expanduser().resolve())
        for raw_default in entry.get("default_paths", []):
            candidate_roots.append(_expand_path(str(raw_default), home_override))

        for root in candidate_roots:
            if not root.exists():
                continue
            files = _bounded_walk_files(
                root,
                max_depth=max_depth,
                skip_dirs=skip_dirs,
                max_file_bytes=max_bytes,
                allow_unbounded_sqlite=allow_unbounded_sqlite,
            )
            for file_path in files:
                resolved_str = str(file_path.resolve())
                if resolved_str in seen_paths:
                    continue
                if root.is_file() or _matches_any_glob(file_path, root, globs):
                    seen_paths.add(resolved_str)
                    sources.append(
                        _make_source(
                            file_path,
                            harness_id=harness_id,
                            adapter=adapter,
                            kind="local_harness",
                            grid=active,
                        )
                    )
    sources.sort(key=lambda s: (s.harness_id, s.path))
    return sources


def discover_export_paths(
    paths: list[str | Path],
    *,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[DiscoveredSource]:
    """Discover and sniff explicit export files, directories, and ZIP archives."""
    active = grid if grid is not None else load_grid()
    cell = active.resolve_cell(regime=regime)
    max_depth = int(cell["max_discovery_depth"])
    max_bytes = int(cell["max_file_bytes"])
    allow_unbounded_sqlite = bool(cell["allow_unbounded_sqlite_stores"])
    skip_dirs = set(active.const("skip_dir_names"))
    registry = load_harness_registry()
    supported_exts = set(str(ext).lower() for ext in registry.get("supported_export_extensions", []))

    seen_paths: set[str] = set()
    sources: list[DiscoveredSource] = []

    for raw_target in paths:
        root = Path(raw_target).expanduser().resolve()
        if not root.exists():
            continue
        files = _bounded_walk_files(
            root,
            max_depth=max_depth,
            skip_dirs=skip_dirs,
            max_file_bytes=max_bytes,
            allow_unbounded_sqlite=allow_unbounded_sqlite,
        )
        for file_path in files:
            ext_lower = file_path.suffix.lower()
            if ext_lower not in supported_exts:
                if ext_lower != "":
                    continue
                from .document_adapters import sniff_document_kind

                if sniff_document_kind(file_path) not in {"pdf", "docx", "pptx"}:
                    continue
            resolved_str = str(file_path.resolve())
            if resolved_str in seen_paths:
                continue
            seen_paths.add(resolved_str)
            harness_id, adapter = sniff_source_format(file_path)
            sources.append(
                _make_source(
                    file_path,
                    harness_id=harness_id,
                    adapter=adapter,
                    kind="export_archive",
                    grid=active,
                )
            )
    sources.sort(key=lambda s: (s.harness_id, s.path))
    return sources


def discover_all_sources(
    *,
    include_local: bool = True,
    export_paths: list[str | Path] | None = None,
    harnesses: list[str] | None = None,
    home_override: Path | None = None,
    grid: NodeGrid | None = None,
    regime: str | None = None,
) -> list[DiscoveredSource]:
    """Combine bounded local harness discovery and explicit export path discovery."""
    active = grid if grid is not None else load_grid()
    combined: dict[str, DiscoveredSource] = {}
    if include_local:
        for src in discover_local_harnesses(
            harnesses=harnesses,
            home_override=home_override,
            grid=active,
            regime=regime,
        ):
            combined[src.path] = src
    if export_paths:
        for src in discover_export_paths(export_paths, grid=active, regime=regime):
            combined[src.path] = src
    return sorted(combined.values(), key=lambda s: (s.harness_id, s.path))
