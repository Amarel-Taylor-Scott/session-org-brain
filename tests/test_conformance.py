"""Strict mechanical conformance gate tests for session-org-brain."""

from __future__ import annotations

import re
from pathlib import Path

from session_org_brain.gates import (
    AbsoluteHomePathGate,
    AnalogEpistemicLanguageGate,
    DomainAgnosticNamingGate,
    NoLocalOllamaGate,
    SecretFirewallGate,
    StdlibOnlyImportGate,
    ZeroEmDashGate,
    ZeroHardcodedValuesAstGate,
    run_all_gates,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PINNED_USES_RE = re.compile(r"uses:\s+([A-Za-z0-9_.\-/]+)@([0-9a-f]{40})\b")
ANY_USES_RE = re.compile(r"uses:\s+([^\s#]+)")


def test_all_eight_conformance_gates_pass_on_repo() -> None:
    report = run_all_gates(REPO_ROOT)
    failed = [g for g in report["gates"] if not g["passed"]]
    assert report["all_passed"], f"Conformance failures: {failed}"


def test_gates_catch_synthetic_violations() -> None:
    assert not ZeroHardcodedValuesAstGate().scan_source("LIMIT = 42\n").passed
    assert not StdlibOnlyImportGate().scan_source("import requests\n").passed
    assert not ZeroEmDashGate().scan_text("bad " + chr(8212) + " text").passed

    fake_home = "/" + "home" + "/" + "someone" + "/workspace"
    assert not AbsoluteHomePathGate().scan_text(fake_home).passed

    banned_vertical = bytes.fromhex("7265616c5f657374617465").decode("ascii")
    assert not DomainAgnosticNamingGate().scan_text(f"class {banned_vertical}_router: pass").passed

    fake_secret = "gh" + "p_" + ("Zz99Yy88Xx" * 3)
    assert not SecretFirewallGate().scan_text(f"token={fake_secret}").passed

    legacy_phrase = bytes.fromhex("636f6d70616e79206d656d6f7279").decode("ascii")
    assert not AnalogEpistemicLanguageGate().scan_text(f"build {legacy_phrase}").passed

    bad_local = "http://127.0.0.1:" + "114" + "34/api/generate"
    assert not NoLocalOllamaGate().scan_text(bad_local).passed


def test_github_actions_are_sha_pinned() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    all_uses = ANY_USES_RE.findall(ci_text)
    pinned = PINNED_USES_RE.findall(ci_text)
    assert len(all_uses) >= 2
    assert len(pinned) == len(all_uses)


def test_skill_md_parity_if_installed() -> None:
    repo_skill = REPO_ROOT / "SKILL.md"
    installed = Path.home() / ".agents" / "skills" / "session-org-brain" / "SKILL.md"
    assert repo_skill.is_file()
    if installed.is_file():
        assert repo_skill.read_text(encoding="utf-8") == installed.read_text(encoding="utf-8")
