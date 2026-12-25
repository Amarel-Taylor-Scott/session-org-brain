"""Deterministic canonicalization, SHA-256 receipts, and fail-closed secret/PII firewall."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .grid_runtime import NodeGrid, load_grid, load_json_config

_REDACTION_FILENAME = "redaction_rules.json"
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RUN_RE = re.compile(r"[ \t]+")
_BLANKLINE_RUN_RE = re.compile(r"\n\n+")


@dataclass(frozen=True)
class RedactionReceipt:
    """Deterministic audit record of secret and PII redactions applied to a text block."""

    clean_text: str
    secret_hits: int
    pii_hits: int
    rule_counts: dict[str, int] = field(default_factory=dict)


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize any JSON-compatible payload into canonical UTF-8 bytes with sorted keys."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    """Return full SHA-256 hex digest of a canonicalized JSON payload."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_text(text: str) -> str:
    """Return full SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_id(seed_text: str, grid: NodeGrid | None = None) -> str:
    """Return deterministic short hex identifier whose length is governed by the grid."""
    active = grid if grid is not None else load_grid()
    length = int(active.const("short_id_hex_length"))
    return sha256_text(seed_text)[:length]


def normalize_timestamp(raw: Any, grid: NodeGrid | None = None) -> str:
    """Convert Unix seconds, Unix milliseconds, or ISO-8601 strings to UTC ISO-8601."""
    if raw is None or raw == "":
        return ""
    active = grid if grid is not None else load_grid()
    ms_threshold = int(active.const("ms_epoch_threshold"))
    ms_per_second = float(active.const("ms_per_second"))
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        numeric = float(raw)
        if numeric <= 0.0:
            return ""
        if numeric >= float(ms_threshold):
            numeric = numeric / ms_per_second
        try:
            dt = datetime.fromtimestamp(numeric, tz=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OverflowError, OSError, ValueError):
            return ""
    text = str(raw).strip()
    if not text:
        return ""
    if text.isdigit():
        return normalize_timestamp(int(text), grid=active)
    try:
        numeric_str = float(text)
        return normalize_timestamp(numeric_str, grid=active)
    except ValueError:
        pass
    cleaned = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return text


class TextCanonicalizerAndFirewall:
    """Applies NFKC + stealth scrubbing and fail-closed secret/PII redaction."""

    def __init__(self, rules: dict[str, Any] | None = None) -> None:
        cfg = rules if rules is not None else load_json_config(_REDACTION_FILENAME)
        self._stealth_chars: tuple[str, ...] = tuple(str(ch) for ch in cfg.get("stealth_codepoints", []))
        self._secret_rules: list[tuple[str, str, re.Pattern[str]]] = [
            (str(r["id"]), str(r["replacement"]), re.compile(str(r["regex"])))
            for r in cfg.get("secret_patterns", [])
        ]
        self._pii_rules: list[tuple[str, str, re.Pattern[str]]] = [
            (str(r["id"]), str(r["replacement"]), re.compile(str(r["regex"])))
            for r in cfg.get("pii_patterns", [])
        ]

    def canonicalize(self, text: str) -> str:
        """Apply NFKC normalization, stealth-character stripping, and control-char scrubbing."""
        if not text:
            return ""
        normalized = unicodedata.normalize("NFKC", text)
        for ch in self._stealth_chars:
            if ch in normalized:
                normalized = normalized.replace(ch, "")
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = _CONTROL_CHAR_RE.sub("", normalized)
        normalized = _WHITESPACE_RUN_RE.sub(" ", normalized)
        normalized = _BLANKLINE_RUN_RE.sub("\n\n", normalized)
        return normalized.strip()

    def scrub(
        self,
        text: str,
        *,
        redact_secrets: bool = True,
        redact_pii: bool = False,
    ) -> RedactionReceipt:
        """Canonicalize text and fail-closed scrub secrets (and optional PII)."""
        working = self.canonicalize(text)
        counts: dict[str, int] = {}
        secret_hits = 0
        pii_hits = 0
        if redact_secrets and working:
            for rule_id, replacement, pattern in self._secret_rules:
                working, matched = pattern.subn(replacement, working)
                if matched > 0:
                    secret_hits += matched
                    counts[rule_id] = counts.get(rule_id, 0) + matched
        if redact_pii and working:
            for rule_id, replacement, pattern in self._pii_rules:
                working, matched = pattern.subn(replacement, working)
                if matched > 0:
                    pii_hits += matched
                    counts[rule_id] = counts.get(rule_id, 0) + matched
        return RedactionReceipt(
            clean_text=working,
            secret_hits=secret_hits,
            pii_hits=pii_hits,
            rule_counts=counts,
        )

    def detect_secret_hits(self, text: str) -> list[str]:
        """Return rule IDs matched in text without modifying it."""
        canonical = self.canonicalize(text)
        hits: list[str] = []
        for rule_id, _replacement, pattern in self._secret_rules:
            if pattern.search(canonical):
                hits.append(rule_id)
        return hits
