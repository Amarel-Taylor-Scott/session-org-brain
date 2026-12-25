"""Configuration Settings Grid runtime, boundary auto-expansion, and explicit state machines."""

from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_GRID_ENV_VAR = "SESSION_ORG_BRAIN_GRID_PATH"
_CONFIG_DIR_ENV_VAR = "SESSION_ORG_BRAIN_CONFIG_DIR"
_GRID_FILENAME = "framework_grid.json"
_SHARE_CONFIG_PARTS = ("share", "session_org_brain", "config")


class GridValidationError(ValueError):
    """Raised when a settings grid, parameter bound, constraint, or state move fails."""


def resolve_config_dir() -> Path:
    """Resolve the declarative JSON config directory across dev, editable, and wheel installs."""
    env_dir = os.environ.get(_CONFIG_DIR_ENV_VAR)
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if candidate.is_dir():
            return candidate
    repo_candidate = Path(__file__).resolve().parent.parent.parent / "config"
    if repo_candidate.is_dir():
        return repo_candidate
    for prefix in (Path(sys.prefix), Path(sys.base_prefix)):
        share_candidate = prefix.joinpath(*_SHARE_CONFIG_PARTS)
        if share_candidate.is_dir():
            return share_candidate
    raise GridValidationError("Unable to locate declarative config directory for session-org-brain")


def load_json_config(filename: str) -> dict[str, Any]:
    """Load any declarative JSON config file from the resolved config directory."""
    path = resolve_config_dir() / filename
    if not path.is_file():
        raise GridValidationError(f"Missing declarative config file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GridValidationError(f"Config file must decode to a JSON object: {path}")
    return data


@dataclass(frozen=True)
class ParameterBounds:
    """Bounds metadata with clamping and dynamic boundary auto-expansion."""

    axis_id: str
    kind: str
    low: int | None = None
    high: int | None = None
    step: int | None = None
    choices: tuple[Any, ...] = ()

    def contains(self, value: Any) -> bool:
        if self.kind == "boolean":
            return isinstance(value, bool)
        if self.kind == "choice":
            return any(value == option and type(value) is type(option) for option in self.choices)
        if self.kind == "integer_range":
            if isinstance(value, bool) or not isinstance(value, int):
                return False
            if self.low is None or self.high is None:
                return False
            return int(self.low) <= value <= int(self.high)
        raise GridValidationError(f"Unsupported axis kind '{self.kind}' on '{self.axis_id}'")

    def clamp(self, value: Any) -> Any:
        if self.kind == "integer_range":
            if isinstance(value, bool) or not isinstance(value, int):
                raise GridValidationError(
                    f"Axis '{self.axis_id}' expects int, got {type(value).__name__}"
                )
            if self.low is None or self.high is None:
                raise GridValidationError(f"Axis '{self.axis_id}' missing bounds")
            if value < self.low:
                return int(self.low)
            if value > self.high:
                return int(self.high)
            return int(value)
        if not self.contains(value):
            raise GridValidationError(f"Value {value!r} is outside domain for '{self.axis_id}'")
        return value

    def expand_for_value(self, value: Any, margin_steps: int) -> ParameterBounds:
        if margin_steps < 1:
            raise GridValidationError("margin_steps must be at least 1")
        if self.kind == "integer_range":
            if isinstance(value, bool) or not isinstance(value, int):
                raise GridValidationError(
                    f"Cannot expand integer_range '{self.axis_id}' with {type(value).__name__}"
                )
            if self.low is None or self.high is None or self.step is None:
                raise GridValidationError(f"Axis '{self.axis_id}' missing integer range metadata")
            new_low = int(self.low)
            new_high = int(self.high)
            if value < new_low:
                new_low = value - (int(self.step) * margin_steps)
            if value > new_high:
                new_high = value + (int(self.step) * margin_steps)
            return ParameterBounds(
                axis_id=self.axis_id,
                kind=self.kind,
                low=new_low,
                high=new_high,
                step=int(self.step),
                choices=self.choices,
            )
        if self.kind == "choice":
            if self.contains(value):
                return self
            return ParameterBounds(
                axis_id=self.axis_id,
                kind=self.kind,
                choices=self.choices + (value,),
            )
        raise GridValidationError(f"Cannot expand boolean axis '{self.axis_id}'")


@dataclass(frozen=True)
class NodeParameter:
    """Single declared parameter axis inside a NodeGrid."""

    axis_id: str
    bounds: ParameterBounds

    @classmethod
    def from_raw(cls, axis_id: str, raw: dict[str, Any]) -> NodeParameter:
        if not isinstance(raw, dict) or "kind" not in raw:
            raise GridValidationError(f"Axis '{axis_id}' must declare a 'kind'")
        kind = str(raw["kind"])
        if kind == "integer_range":
            for req in ("low", "high", "step"):
                if req not in raw:
                    raise GridValidationError(f"Axis '{axis_id}' missing '{req}'")
            low = raw["low"]
            high = raw["high"]
            step = raw["step"]
            if (
                isinstance(low, bool)
                or isinstance(high, bool)
                or isinstance(step, bool)
                or not isinstance(low, int)
                or not isinstance(high, int)
                or not isinstance(step, int)
            ):
                raise GridValidationError(f"Axis '{axis_id}' integer bounds must be int")
            if low > high or step < 1:
                raise GridValidationError(f"Axis '{axis_id}' has invalid integer range")
            return cls(
                axis_id=axis_id,
                bounds=ParameterBounds(axis_id=axis_id, kind=kind, low=low, high=high, step=step),
            )
        if kind == "choice":
            choices = raw.get("choices")
            if not isinstance(choices, list) or not choices:
                raise GridValidationError(f"Axis '{axis_id}' must declare non-empty choices")
            return cls(
                axis_id=axis_id,
                bounds=ParameterBounds(axis_id=axis_id, kind=kind, choices=tuple(choices)),
            )
        if kind == "boolean":
            return cls(axis_id=axis_id, bounds=ParameterBounds(axis_id=axis_id, kind=kind))
        raise GridValidationError(f"Unsupported axis kind '{kind}' on '{axis_id}'")

    def to_raw(self) -> dict[str, Any]:
        if self.bounds.kind == "integer_range":
            return {
                "kind": self.bounds.kind,
                "low": self.bounds.low,
                "high": self.bounds.high,
                "step": self.bounds.step,
            }
        if self.bounds.kind == "choice":
            return {"kind": self.bounds.kind, "choices": list(self.bounds.choices)}
        return {"kind": self.bounds.kind}


@dataclass
class ExplicitStateMachine:
    """Data-driven finite state machine enforcing declared transitions only."""

    states: tuple[str, ...]
    transitions: dict[str, tuple[str, ...]]
    current_state: str
    history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.current_state not in self.states:
            raise GridValidationError(f"Initial state '{self.current_state}' is not declared")
        if not self.history:
            self.history.append(self.current_state)

    def advance(self, target_state: str) -> str:
        allowed = self.transitions.get(self.current_state, ())
        if target_state not in allowed:
            raise GridValidationError(
                f"Illegal transition '{self.current_state}' -> '{target_state}'; allowed={list(allowed)}"
            )
        self.current_state = target_state
        self.history.append(target_state)
        return self.current_state


@dataclass
class GridLedger:
    """Tracks configuration cell lifecycle strictly along declared ledger states."""

    states: tuple[str, ...]
    entries: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def register(self, cell_id: str, metadata: dict[str, Any] | None = None) -> str:
        if not self.states:
            raise GridValidationError("Ledger states must be non-empty")
        initial = self.states[0]
        if cell_id in self.entries:
            raise GridValidationError(f"Cell '{cell_id}' is already registered")
        self.entries[cell_id] = [
            {"state": initial, "metadata": copy.deepcopy(metadata) if metadata else {}}
        ]
        return initial

    def current_state(self, cell_id: str) -> str:
        if cell_id not in self.entries or not self.entries[cell_id]:
            raise GridValidationError(f"Unknown cell '{cell_id}'")
        return str(self.entries[cell_id][-1]["state"])

    def advance(
        self,
        cell_id: str,
        target_state: str,
        evidence: dict[str, Any] | None = None,
    ) -> str:
        current = self.current_state(cell_id)
        if target_state not in self.states:
            raise GridValidationError(f"Unknown ledger state '{target_state}'")
        cur_idx = self.states.index(current)
        next_idx = self.states.index(target_state)
        if next_idx != cur_idx + 1:
            raise GridValidationError(
                f"Ledger cell '{cell_id}' must step sequentially; cannot move '{current}' -> '{target_state}'"
            )
        self.entries[cell_id].append(
            {"state": target_state, "metadata": copy.deepcopy(evidence) if evidence else {}}
        )
        return target_state

    def is_promoted(self, cell_id: str) -> bool:
        return self.current_state(cell_id) == self.states[-1]


class NodeGrid:
    """Multi-dimensional declarative settings grid with constraints and auto-expansion."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = copy.deepcopy(raw)
        self.schema_id = str(raw.get("schema_id", ""))
        self.version = str(raw.get("version", ""))
        self.generation = int(raw.get("generation", 1))
        self.default_regime = str(raw.get("default_regime", "default"))
        raw_axes = raw.get("axes")
        if not isinstance(raw_axes, dict) or not raw_axes:
            raise GridValidationError("Grid must define a non-empty 'axes' mapping")
        self.axes: dict[str, NodeParameter] = {
            axis_id: NodeParameter.from_raw(axis_id, spec)
            for axis_id, spec in raw_axes.items()
        }
        self.constraints: list[dict[str, Any]] = list(raw.get("constraints", []))
        self.regimes: dict[str, dict[str, Any]] = copy.deepcopy(raw.get("regimes", {}))
        self.constants: dict[str, Any] = copy.deepcopy(raw.get("constants", {}))
        self.ledger_states: tuple[str, ...] = tuple(str(s) for s in raw.get("ledger_states", []))
        self.pipeline_states: tuple[str, ...] = tuple(str(s) for s in raw.get("pipeline_states", []))
        raw_trans = raw.get("pipeline_transitions", {})
        self.pipeline_transitions: dict[str, tuple[str, ...]] = {
            str(src): tuple(str(dst) for dst in dsts)
            for src, dsts in raw_trans.items()
        }
        if self.default_regime not in self.regimes:
            raise GridValidationError(f"Default regime '{self.default_regime}' missing from regimes")
        for regime_name in self.regimes:
            self.resolve_cell(regime=regime_name)

    def const(self, key: str) -> Any:
        if key not in self.constants:
            raise GridValidationError(f"Missing grid constant '{key}'")
        return copy.deepcopy(self.constants[key])

    def new_ledger(self) -> GridLedger:
        return GridLedger(states=self.ledger_states)

    def new_pipeline_machine(self) -> ExplicitStateMachine:
        if not self.pipeline_states:
            raise GridValidationError("Grid has no declared pipeline_states")
        return ExplicitStateMachine(
            states=self.pipeline_states,
            transitions=self.pipeline_transitions,
            current_state=self.pipeline_states[0],
        )

    def _validate_constraints(self, cell: dict[str, Any]) -> None:
        for rule in self.constraints:
            axis = str(rule.get("axis", ""))
            if "must_equal" in rule and cell.get(axis) != rule["must_equal"]:
                raise GridValidationError(
                    f"Constraint '{rule.get('id', axis)}' violated: {axis}={cell.get(axis)!r}"
                )

    def resolve_cell(
        self,
        regime: str | None = None,
        overrides: dict[str, Any] | None = None,
        clamp: bool = True,
    ) -> dict[str, Any]:
        target_regime = regime or self.default_regime
        if target_regime not in self.regimes:
            raise GridValidationError(f"Unknown regime '{target_regime}'")
        merged = copy.deepcopy(self.regimes[target_regime])
        if overrides:
            for key, val in overrides.items():
                if key not in self.axes:
                    raise GridValidationError(f"Unknown grid axis override '{key}'")
                merged[key] = val
        resolved: dict[str, Any] = {}
        for axis_id, param in self.axes.items():
            if axis_id not in merged:
                raise GridValidationError(f"Regime '{target_regime}' missing axis '{axis_id}'")
            raw_val = merged[axis_id]
            resolved[axis_id] = param.bounds.clamp(raw_val) if clamp else raw_val
            if not param.bounds.contains(resolved[axis_id]):
                raise GridValidationError(
                    f"Axis '{axis_id}' value {resolved[axis_id]!r} out of bounds"
                )
        self._validate_constraints(resolved)
        return resolved

    def expand_boundary(
        self,
        axis_id: str,
        observed_optimum: Any,
        margin_steps: int | None = None,
    ) -> NodeGrid:
        """Create a next-generation NodeGrid when an empirical optimum exceeds current bounds."""
        if axis_id not in self.axes:
            raise GridValidationError(f"Unknown axis '{axis_id}' for boundary expansion")
        default_cell = self.resolve_cell(regime=self.default_regime)
        steps = margin_steps if margin_steps is not None else int(default_cell["auto_expand_margin_steps"])
        param = self.axes[axis_id]
        expanded = param.bounds.expand_for_value(observed_optimum, steps)
        next_raw = copy.deepcopy(self._raw)
        next_raw["generation"] = self.generation + 1
        next_raw["axes"][axis_id] = NodeParameter(axis_id=axis_id, bounds=expanded).to_raw()
        return NodeGrid(next_raw)

    def status_summary(self, regime: str | None = None) -> dict[str, Any]:
        active_regime = regime or self.default_regime
        cell = self.resolve_cell(regime=active_regime)
        return {
            "schema_id": self.schema_id,
            "version": self.version,
            "generation": self.generation,
            "regime": active_regime,
            "available_regimes": sorted(self.regimes.keys()),
            "axis_count": len(self.axes),
            "ledger_states": list(self.ledger_states),
            "pipeline_states": list(self.pipeline_states),
            "resolved_cell": cell,
        }


def load_grid(path: str | Path | None = None) -> NodeGrid:
    """Load the framework NodeGrid from an explicit path, env override, or package config."""
    if path is not None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return NodeGrid(raw)
    env_path = os.environ.get(_GRID_ENV_VAR)
    if env_path:
        raw = json.loads(Path(env_path).expanduser().read_text(encoding="utf-8"))
        return NodeGrid(raw)
    return NodeGrid(load_json_config(_GRID_FILENAME))
