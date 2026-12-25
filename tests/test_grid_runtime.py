"""Tests for NodeGrid, ParameterBounds, boundary auto-expansion, GridLedger, and ExplicitStateMachine."""

from __future__ import annotations

import pytest

from session_org_brain.grid_runtime import GridValidationError, load_grid


def test_all_regimes_resolve_and_enforce_constraints() -> None:
    grid = load_grid()
    summary = grid.status_summary()
    assert summary["generation"] == 1
    assert summary["resolved_cell"]["default_usable_confidence_0_100"] == 70
    assert summary["resolved_cell"]["local_inference_fallback"] is False
    assert summary["resolved_cell"]["redact_secrets_fail_closed"] is True
    for regime in ("default", "strict_audit", "fast_triage", "deep_discovery"):
        cell = grid.resolve_cell(regime=regime)
        assert cell["local_inference_fallback"] is False
        assert cell["redact_secrets_fail_closed"] is True

    with pytest.raises(GridValidationError):
        grid.resolve_cell(overrides={"local_inference_fallback": True})

    with pytest.raises(GridValidationError):
        grid.resolve_cell(overrides={"redact_secrets_fail_closed": False})


def test_clamping_and_dynamic_boundary_auto_expansion() -> None:
    grid = load_grid()
    clamped = grid.resolve_cell(overrides={"top_k_default": 9999}, clamp=True)
    assert clamped["top_k_default"] == 100

    with pytest.raises(GridValidationError):
        grid.resolve_cell(overrides={"top_k_default": 9999}, clamp=False)

    expanded = grid.expand_boundary("top_k_default", observed_optimum=250)
    assert expanded.generation == grid.generation + 1
    unclamped = expanded.resolve_cell(overrides={"top_k_default": 250}, clamp=False)
    assert unclamped["top_k_default"] == 250

    expanded_choice = expanded.expand_boundary("embedding_dimensions", observed_optimum=768)
    assert expanded_choice.resolve_cell(overrides={"embedding_dimensions": 768})["embedding_dimensions"] == 768


def test_grid_ledger_sequential_progression_only() -> None:
    grid = load_grid()
    ledger = grid.new_ledger()
    assert ledger.register("cell_a") == "represented"

    with pytest.raises(GridValidationError):
        ledger.advance("cell_a", "promoted")

    for state in ("applicable", "proposed", "dispatched", "evaluated", "verified", "promoted"):
        assert ledger.advance("cell_a", state) == state
    assert ledger.is_promoted("cell_a") is True


def test_explicit_pipeline_state_machine() -> None:
    grid = load_grid()
    machine = grid.new_pipeline_machine()
    assert machine.current_state == "initialized"

    with pytest.raises(GridValidationError):
        machine.advance("analyzed")

    for step in ("discovered", "ingested", "redacted", "analyzed", "indexed", "exported", "verified"):
        machine.advance(step)
    assert machine.current_state == "verified"
    assert len(machine.history) == 8
