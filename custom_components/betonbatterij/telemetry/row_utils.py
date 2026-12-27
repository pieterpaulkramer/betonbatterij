"""Shared RingBuffer row construction, output merging, and valve parsing.

Pure Python module with zero `homeassistant.*` imports so both offline tests
and runtime Home Assistant modules share identical 60-column row schemas and
3-way valve normalization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from ..const import (
    FLAG_OPEN_WIN_KT,
    FLAG_OPEN_WIN_WK,
    OFFLINE_HA_STATES,
    RINGBUFFER_FLOAT_COLS,
    RINGBUFFER_INT_COLS,
)

if TYPE_CHECKING:
    from ..domain.contracts import ThermalTwinProtocol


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
