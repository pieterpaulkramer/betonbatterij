"""Shared RingBuffer row construction, output merging, and JSON helpers.

Pure Python module with zero `homeassistant.*` imports so both offline tests
and runtime Home Assistant platforms share identical row schemas, JSON
sanitization, and rotameter flow-rate clamping.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import is_dataclass
from typing import TYPE_CHECKING, Any, Literal

from ..const import (
    ALL_HYDRAULIC_GROUPS,
    DEFAULT_FLOW_RATES_L_MIN,
    FLAG_OPEN_WIN_KT,
    FLAG_OPEN_WIN_WK,
    FLOW_OPTION_KEYS,
    FLOW_RATE_MAX_L_MIN,
    FLOW_RATE_MIN_L_MIN,
    RINGBUFFER_FLOAT_COLS,
    RINGBUFFER_INT_COLS,
)
from ..domain.primitives import to_jsonable

if TYPE_CHECKING:
    from ..domain.contracts import ThermalTwinProtocol

OFFLINE_HA_STATES: frozenset[str] = frozenset({"unavailable", "unknown", "none", ""})


def parse_threeway_valve(raw_state: str | None) -> Literal["Room", "Tank", "unknown"]:
    """Parse HeishaMon 3-way valve state into `'Room'`, `'Tank'`, or `'unknown'`."""
    if raw_state is None:
        return "unknown"
    norm = raw_state.strip().lower()
    if norm in OFFLINE_HA_STATES:
        return "unknown"
    if "tank" in norm or "dhw" in norm:
        return "Tank"
    if "room" in norm or "heat" in norm or norm == "0":
        return "Room"
    return "unknown"


def to_plain_dict(obj: object) -> dict[str, Any]:
    """Convert a dataclass or mapping into an `orjson`-safe plain `dict`.

    Args:
        obj: Dataclass instance, mapping, or `None`.

    Returns:
        Sanitized dictionary, or `{}` if `obj` is `None` or not dict-like.
    """
    if obj is None:
        return {}
    if (is_dataclass(obj) and not isinstance(obj, type)) or isinstance(obj, Mapping):
        sanitized = to_jsonable(obj)
        if isinstance(sanitized, dict):
            return sanitized
    return {}


def make_empty_raw_row(ts_utc: int, flags: int = 0) -> dict[str, float | int]:
    """Build a 60-column RingBuffer row dictionary initialized from `const.py`.

    Int columns default to `0` (with `ts_utc` and `flags` populated) and float
    columns default to `math.nan` so callers never drift from the canonical
    `RINGBUFFER_INT_COLS` / `RINGBUFFER_FLOAT_COLS` schema.

    Args:
        ts_utc: Aligned UTC epoch timestamp [s].
        flags: Initial status bitmask flags.

    Returns:
        Dictionary containing every key in `const.RINGBUFFER_ALL_COLS`.
    """
    row: dict[str, float | int] = {col: 0 for col in RINGBUFFER_INT_COLS}
    row["ts_utc"] = ts_utc
    row["flags"] = flags
    for col in RINGBUFFER_FLOAT_COLS:
        row[col] = math.nan
    return row


def apply_engine_outputs_to_row(
    raw_row: dict[str, float | int],
    outputs: Mapping[str, float | int | bool],
    *,
    engine: ThermalTwinProtocol | None = None,
    open_window_wk: bool = False,
    open_window_kt: bool = False,
) -> None:
    """Merge engine estimator outputs and open-window flags into `raw_row`.

    Args:
        raw_row: Mutable 60-column RingBuffer row dictionary to update in place.
        outputs: Output mapping returned by `DigitalTwinEngine.process_5m_window`.
        engine: Optional engine instance queried for live `open_window_active`
            snapshot flags.
        open_window_wk: Explicit living-room open-window flag override.
        open_window_kt: Explicit attic-office open-window flag override.
    """
    for key, val in outputs.items():
        if key in ("open_window_wk", "open_window_kt"):
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            raw_row[key] = val

    win_wk = bool(open_window_wk or outputs.get("open_window_wk", False))
    win_kt = bool(open_window_kt or outputs.get("open_window_kt", False))
    if engine is not None:
        win_wk = win_wk or engine.get_zone_snapshot("wk").open_window_active
        win_kt = win_kt or engine.get_zone_snapshot("kantoor").open_window_active

    flags = int(raw_row.get("flags", 0))
    if win_wk:
        flags |= FLAG_OPEN_WIN_WK
    if win_kt:
        flags |= FLAG_OPEN_WIN_KT
    raw_row["flags"] = flags


def extract_flow_rates_from_options(
    options: Mapping[str, object] | None,
) -> dict[str, float]:
    """Read and clamp the 10 manifold rotameter flow rates from an options mapping.

    Args:
        options: Home Assistant `ConfigEntry.options` mapping (or `None`).

    Returns:
        Dictionary mapping every group in `ALL_HYDRAULIC_GROUPS` to a finite
        flow rate clamped to `[FLOW_RATE_MIN_L_MIN, FLOW_RATE_MAX_L_MIN]`.
    """
    flows: dict[str, float] = {}
    opts = options or {}
    for group in ALL_HYDRAULIC_GROUPS:
        opt_key = FLOW_OPTION_KEYS[group]
        raw = opts.get(opt_key, DEFAULT_FLOW_RATES_L_MIN[group])
        try:
            if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
                raise TypeError("Non-numeric flow rate is invalid")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError("Non-finite flow rate")
            flows[group] = max(FLOW_RATE_MIN_L_MIN, min(FLOW_RATE_MAX_L_MIN, val))
        except (TypeError, ValueError):
            flows[group] = DEFAULT_FLOW_RATES_L_MIN[group]
    return flows
