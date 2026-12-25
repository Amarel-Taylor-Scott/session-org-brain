"""Mechanical static and runtime conformance gates for session-org-brain."""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canonical import TextCanonicalizerAndFirewall
from .grid_runtime import NodeGrid, load_grid, load_json_config

_REDACTION_FILENAME = "redaction_rules.json"
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SPLIT_TOKEN_RE = re.compile(r"[^a-zA-Z0-9]+")
_HOME_PATH_RE = re.compile(r"(?:/home/[A-Za-z0-9._\-]+/|/Users/[A-Za-z0-9._\-]+/)")
_EM_DASH = "\u2014"


@dataclass(frozen=True)
class GateFinding:
    """Single deterministic conformance finding."""

    gate: str
    location: str
    message: str


@dataclass
class GateResult:
    """Outcome summary for a single conformance gate."""

    gate: str
    findings: list[GateFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


def _resolve_grid(grid: NodeGrid | None) -> NodeGrid:
    return grid if grid is not None else load_grid()


def _should_skip(path: Path, skip_dirs: set[str]) -> bool:
    for part in path.parts:
        if part in skip_dirs or part.endswith(".egg-info"):
            return True
    return False


def _iter_scan_files(root: Path, *, skip_dirs: set[str], extensions: set[str]) -> list[Path]:
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if _should_skip(rel, skip_dirs):
            continue
        if path.is_file() and path.suffix.lower() in extensions:
            found.append(path)
    return found


def _tokenize_identifier(text: str) -> list[str]:
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", text)
    parts = [tok.lower() for tok in _SPLIT_TOKEN_RE.split(spaced) if tok]
    tokens = list(parts)
    idx = 0
    while idx + 1 < len(parts):
        tokens.append(f"{parts[idx]}_{parts[idx + 1]}")
        tokens.append(f"{parts[idx]}{parts[idx + 1]}")
        tokens.append(f"{parts[idx]} {parts[idx + 1]}")
        idx += 1
    return tokens


class ZeroHardcodedValuesAstGate:
    """Rejects numeric literals outside declared algebraic identities in Python AST."""

    gate_name = "ZeroHardcodedValuesAstGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._allowed: set[int | float] = set(active.const("allowed_numeric_literals"))

    def scan_source(self, source: str, location: str = "<source>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        tree = ast.parse(source, filename=location)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                value = node.value
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float, complex)) and value not in self._allowed:
                    lineno = getattr(node, "lineno", 0)
                    result.findings.append(
                        GateFinding(
                            gate=self.gate_name,
                            location=f"{location}:{lineno}",
                            message=f"Disallowed numeric literal {value!r}",
                        )
                    )
        return result

    def scan_paths(self, paths: list[Path]) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in sorted(paths):
            if path.is_file() and path.suffix == ".py":
                sub = self.scan_source(path.read_text(encoding="utf-8"), location=str(path))
                result.findings.extend(sub.findings)
        return result


class StdlibOnlyImportGate:
    """Verifies Python source imports only Python stdlib and internal package modules."""

    gate_name = "StdlibOnlyImportGate"

    def __init__(self, local_packages: set[str] | None = None) -> None:
        self._allowed = set(sys.stdlib_module_names) | (local_packages or {"session_org_brain"})

    def scan_source(self, source: str, location: str = "<source>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        tree = ast.parse(source, filename=location)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in self._allowed:
                        result.findings.append(
                            GateFinding(
                                gate=self.gate_name,
                                location=f"{location}:{getattr(node, 'lineno', 0)}",
                                message=f"Non-stdlib import '{alias.name}'",
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 or not node.module:
                    continue
                top = node.module.split(".")[0]
                if top not in self._allowed:
                    result.findings.append(
                        GateFinding(
                            gate=self.gate_name,
                            location=f"{location}:{getattr(node, 'lineno', 0)}",
                            message=f"Non-stdlib import from '{node.module}'",
                        )
                    )
        return result

    def scan_paths(self, paths: list[Path]) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in sorted(paths):
            if path.is_file() and path.suffix == ".py":
                sub = self.scan_source(path.read_text(encoding="utf-8"), location=str(path))
                result.findings.extend(sub.findings)
        return result


class DomainAgnosticNamingGate:
    """Rejects vertical-coupled names via SHA-256 digests stored in the grid."""

    gate_name = "DomainAgnosticNamingGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._banned: set[str] = set(active.const("banned_token_sha256_digests"))
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))
        self._digest_len: int = int(active.const("digest_hex_length"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        seen: set[str] = set()
        for tok in _tokenize_identifier(text):
            digest = _sha256_hex(tok)
            if digest in self._banned and digest not in seen:
                seen.add(digest)
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=location,
                        message=f"Matched vertical token digest {digest[:self._digest_len]}",
                    )
                )
        return result

    def scan_tree(self, root: Path) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in _iter_scan_files(root, skip_dirs=self._skip_dirs, extensions=self._extensions):
            rel = str(path.relative_to(root))
            result.findings.extend(self.scan_text(rel, location=rel).findings)
            result.findings.extend(self.scan_text(path.read_text(encoding="utf-8", errors="replace"), location=rel).findings)
        return result


class ZeroEmDashGate:
    """Rejects em dashes across repository files."""

    gate_name = "ZeroEmDashGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        if _EM_DASH in text:
            result.findings.append(
                GateFinding(
                    gate=self.gate_name,
                    location=location,
                    message="Disallowed em dash character found",
                )
            )
        return result

    def scan_tree(self, root: Path) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in _iter_scan_files(root, skip_dirs=self._skip_dirs, extensions=self._extensions):
            rel = str(path.relative_to(root))
            result.findings.extend(
                self.scan_text(path.read_text(encoding="utf-8", errors="replace"), location=rel).findings
            )
        return result


class AbsoluteHomePathGate:
    """Rejects machine-specific absolute home directory literals."""

    gate_name = "AbsoluteHomePathGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        if _HOME_PATH_RE.search(text):
            result.findings.append(
                GateFinding(
                    gate=self.gate_name,
                    location=location,
                    message="Machine-specific absolute home path literal found",
                )
            )
        return result

    def scan_tree(self, root: Path) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in _iter_scan_files(root, skip_dirs=self._skip_dirs, extensions=self._extensions):
            rel = str(path.relative_to(root))
            result.findings.extend(
                self.scan_text(path.read_text(encoding="utf-8", errors="replace"), location=rel).findings
            )
        return result


class SecretFirewallGate:
    """Rejects leaked tokens, credentials, and private keys across repository trees."""

    gate_name = "SecretFirewallGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))
        self._firewall = TextCanonicalizerAndFirewall()

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for rule_id in self._firewall.detect_secret_hits(text):
            result.findings.append(
                GateFinding(
                    gate=self.gate_name,
                    location=location,
                    message=f"Matched secret pattern '{rule_id}'",
                )
            )
        return result

    def scan_tree(self, root: Path) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in _iter_scan_files(root, skip_dirs=self._skip_dirs, extensions=self._extensions):
            rel = str(path.relative_to(root))
            if rel.endswith("redaction_rules.json"):
                continue
            result.findings.extend(
                self.scan_text(path.read_text(encoding="utf-8", errors="replace"), location=rel).findings
            )
        return result


class AnalogEpistemicLanguageGate:
    """Rejects disallowed non-analog wording phrases via SHA-256 digests."""

    gate_name = "AnalogEpistemicLanguageGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._banned: set[str] = set(active.const("banned_analog_phrase_sha256_digests"))
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))
        self._digest_len: int = int(active.const("digest_hex_length"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        seen: set[str] = set()
        for tok in _tokenize_identifier(text):
            digest = _sha256_hex(tok)
            if digest in self._banned and digest not in seen:
                seen.add(digest)
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=location,
                        message=f"Matched disallowed wording digest {digest[:self._digest_len]}",
                    )
                )
        return result

    def scan_tree(self, root: Path) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in _iter_scan_files(root, skip_dirs=self._skip_dirs, extensions=self._extensions):
            rel = str(path.relative_to(root))
            result.findings.extend(
                self.scan_text(path.read_text(encoding="utf-8", errors="replace"), location=rel).findings
            )
        return result


class NoLocalOllamaGate:
    """Ensures no local Ollama or loopback inference daemon URLs appear in source."""

    gate_name = "NoLocalOllamaGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))
        cfg = load_json_config(_REDACTION_FILENAME)
        self._patterns = [
            re.compile(str(pat), re.IGNORECASE)
            for pat in cfg.get("disallowed_local_inference_patterns", [])
        ]

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for pat in self._patterns:
            if pat.search(text):
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=location,
                        message=f"Matched disallowed local inference pattern '{pat.pattern}'",
                    )
                )
        return result

    def scan_tree(self, root: Path) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for path in _iter_scan_files(root, skip_dirs=self._skip_dirs, extensions=self._extensions):
            rel = str(path.relative_to(root))
            if rel.endswith("redaction_rules.json"):
                continue
            result.findings.extend(
                self.scan_text(path.read_text(encoding="utf-8", errors="replace"), location=rel).findings
            )
        return result


def run_all_gates(root_dir: str | Path, *, grid: NodeGrid | None = None) -> dict[str, Any]:
    """Run all 8 mechanical conformance gates across a package root."""
    active = _resolve_grid(grid)
    root = Path(root_dir).expanduser().resolve()
    src_dir = root / "src" / "session_org_brain"
    py_files = sorted(src_dir.glob("*.py")) if src_dir.is_dir() else []

    results = [
        ZeroHardcodedValuesAstGate(active).scan_paths(py_files),
        StdlibOnlyImportGate().scan_paths(py_files),
        DomainAgnosticNamingGate(active).scan_tree(root),
        ZeroEmDashGate(active).scan_tree(root),
        AbsoluteHomePathGate(active).scan_tree(root),
        SecretFirewallGate(active).scan_tree(root),
        AnalogEpistemicLanguageGate(active).scan_tree(root),
        NoLocalOllamaGate(active).scan_tree(root),
    ]
    all_passed = all(res.passed for res in results)
    return {
        "root": str(root),
        "all_passed": all_passed,
        "gates": [
            {
                "gate": res.gate,
                "passed": res.passed,
                "finding_count": len(res.findings),
                "findings": [
                    {"location": f.location, "message": f.message}
                    for f in res.findings
                ],
            }
            for res in results
        ],
    }
