"""Diagnostic CSV/JSON export and compressed telemetry snapshot encoder.

Owns atomic Syncthing-safe disk export of the 31-column `telemetry_5m.csv` and
`fit_report.json` diagnostic artifacts (`CSV_EXPORT_COLUMNS`,
`export_csv_and_report`, `export_engine_diagnostics`) plus PII-free gzip+base64
telemetry snapshot encoding for the `get_telemetry_snapshot` action.
"""

from __future__ import annotations

import base64
import contextlib
import csv
import datetime
import gzip
import json
import math
import os
import pathlib
import sys
import tempfile
import zlib
from array import array
from collections.abc import Callable, Mapping, Sequence
from typing import IO, TYPE_CHECKING, Any

from custom_components.betonbatterij import const

from ..domain import (
    contracts,
    primitives,
)
from ..domain.calibration import preprocessing
from ..domain.physics import building
from ..domain.twin import (
    priors,
    zoh_kalman,
)

if TYPE_CHECKING:
    from ..domain.twin.engine import DigitalTwinEngine

TELEMETRY_SNAPSHOT_SCHEMA_VERSION: int = 1
TELEMETRY_RINGBUFFER_ENCODING: str = "columnar_le_u32_f32_gzip_b64"
TELEMETRY_EPISODE_BANK_ENCODING: str = "json_gzip_b64"
TELEMETRY_SNAPSHOT_GZIP_LEVEL: int = 6
_TELEMETRY_REDACTED: str = "**REDACTED**"
TELEMETRY_TO_REDACT: frozenset[str] = frozenset(
    {
        "latitude",
        "longitude",
        "latitude_deg",
        "longitude_deg",
        "unique_id",
        "entity_id",
        "schedule_entity_id",
    }
)

CSV_EXPORT_COLUMNS: tuple[str, ...] = (
    "ts_utc",
    "iso_utc",
    "flags",
    "t_out_c",
    "v_wind_ms",
    "i_sol_wk_wm2",
    "i_sol_kt_wm2",
    "tau_screen_wk",
    "t_buf_top_c",
    "t_buf_bot_c",
    "q_sec_tot_w",
    "u_eff_wk",
    "f_flow_wk",
    "t_air_wk_c",
    "t_floor_wk_c",
    "d_est_wk_w",
    "q_fh_wk_w",
    "t_hind6h_wk_c",
    "u_eff_kt",
    "f_flow_kt",
    "t_air_kt_c",
    "t_down_kt_c",
    "q_int_kt_w",
    "p_el_ac_kt_w",
    "t_floor_kt_c",
    "d_est_kt_w",
    "t_hind6h_kt_c",
    "t_surf_wk_c",
    "t_surf_kt_c",
    "p_wp_raw_el_w",
    "f_comp_hz",
)


def _fmt_csv_float(val: float | None, decimals: int) -> str:
    """Formats a finite float to `decimals` places, or `""` when missing."""
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.{decimals}f}"


def _atomic_write_text(
    out_dir: pathlib.Path,
    final_path: pathlib.Path,
    prefix: str,
    write_fn: Callable[[IO[str]], None],
    *,
    newline: str | None = None,
) -> None:
    """Writes text atomically via `.tmp` -> `flush()` -> `fsync()` -> `os.replace()`."""
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_dir,
            prefix=prefix,
            suffix=".tmp",
            delete=False,
            newline=newline,
        ) as handle:
            tmp_path = handle.name
            write_fn(handle)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, final_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
        raise


def _write_csv_and_report(
    export_dir: str | pathlib.Path,
    columns: Mapping[str, Sequence[float | int]],
    fit_report: Mapping[str, Any],
    *,
    flow_map: Mapping[str, float],
    k_hx_by_group: Mapping[str, float],
    buffer_offsets: contracts.BufferSensorOffsets,
    params_wk: contracts.ZoneParameters,
    params_kt: contracts.ZoneParameters,
    site_geometry: contracts.SiteGeometry,
) -> tuple[str, str]:
    """Atomically writes 31-column `telemetry_5m.csv` and `fit_report.json`."""
    out_dir = pathlib.Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_final = out_dir / "telemetry_5m.csv"
    json_final = out_dir / "fit_report.json"

    k_hx_map = dict(k_hx_by_group)
    k_hx_map.setdefault("wk", params_wk.k_hx_w_k)
    k_hx_map.setdefault("kantoor", params_kt.k_hx_w_k)

    hist = preprocessing.preprocess_history_columns(
        columns,
        flow_rates_l_min=flow_map,
        k_hx_by_group=k_hx_map,
        eta_ac_ref=params_kt.eta_ac,
        lat_deg=site_geometry.latitude_deg,
        lon_deg=site_geometry.longitude_deg,
        buffer_offsets=buffer_offsets,
        pv_geometry=site_geometry.pv_geometry,
    )

    n = hist.n_rows
    t_floor_wk_seq = columns.get("t_floor_wk_c", ())
    t_floor_kt_seq = columns.get("t_floor_kt_c", ())
    q_fh_wk_seq = columns.get("q_fh_wk_w", ())
    t_hind_wk_seq = columns.get("t_hind6h_wk_c", ())
    t_hind_kt_seq = columns.get("t_hind6h_kt_c", ())
    p_wp_raw_seq = columns.get("p_wp_raw_el_w", ())

    def _write_csv(f_csv: IO[str]) -> None:
        writer = csv.writer(f_csv)
        writer.writerow(CSV_EXPORT_COLUMNS)
        for k in range(n):
            ts_k = hist.ts_utc[k]
            iso_k = datetime.datetime.fromtimestamp(ts_k, tz=datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            tf_wk = (
                float(t_floor_wk_seq[k])
                if k < len(t_floor_wk_seq)
                else hist.t_air_wk_c[k]
            )
            tf_kt = (
                float(t_floor_kt_seq[k])
                if k < len(t_floor_kt_seq)
                else hist.t_air_kt_c[k]
            )
            q_wk = (
                float(q_fh_wk_seq[k]) if k < len(q_fh_wk_seq) else hist.q_fh_wk_hyd_w[k]
            )
            t_hind_wk = float(t_hind_wk_seq[k]) if k < len(t_hind_wk_seq) else math.nan
            t_hind_kt = float(t_hind_kt_seq[k]) if k < len(t_hind_kt_seq) else math.nan
            p_wp_raw = (
                float(p_wp_raw_seq[k])
                if k < len(p_wp_raw_seq) and primitives.is_finite_float(p_wp_raw_seq[k])
                else 0.0
            )

            t_surf_wk = zoh_kalman.estimate_zone_surface_temp(
                "wk", hist.t_air_wk_c[k], tf_wk, params_wk
            )
            t_surf_kt = zoh_kalman.estimate_zone_surface_temp(
                "kantoor", hist.t_air_kt_c[k], tf_kt, params_kt
            )

            writer.writerow(
                [
                    ts_k,
                    iso_k,
                    hist.flags[k],
                    _fmt_csv_float(hist.t_out_c[k], 2),
                    _fmt_csv_float(hist.v_wind_ms[k], 2),
                    _fmt_csv_float(hist.i_sol_wk_wm2[k], 1),
                    _fmt_csv_float(hist.i_sol_kt_wm2[k], 1),
                    _fmt_csv_float(hist.tau_screen_wk[k], 3),
                    _fmt_csv_float(hist.t_buf_top_c[k], 2),
                    _fmt_csv_float(hist.t_buf_bot_cal_c[k], 2),
                    _fmt_csv_float(hist.q_sec_tot_w[k], 1),
                    _fmt_csv_float(hist.u_eff_wk[k], 3),
                    _fmt_csv_float(hist.f_flow_wk[k], 3),
                    _fmt_csv_float(hist.t_air_wk_c[k], 2),
                    _fmt_csv_float(tf_wk, 3),
                    _fmt_csv_float(hist.d_est_col_wk_w[k], 1),
                    _fmt_csv_float(q_wk, 1),
                    _fmt_csv_float(t_hind_wk, 2),
                    _fmt_csv_float(hist.u_eff_kt[k], 3),
                    _fmt_csv_float(hist.f_flow_kt[k], 3),
                    _fmt_csv_float(hist.t_air_kt_c[k], 2),
                    _fmt_csv_float(hist.t_down_kt_c[k], 2),
                    _fmt_csv_float(hist.q_int_kt_w[k], 1),
                    _fmt_csv_float(hist.p_el_ac_kt_w[k], 1),
                    _fmt_csv_float(tf_kt, 3),
                    _fmt_csv_float(hist.d_est_col_kt_w[k], 1),
                    _fmt_csv_float(t_hind_kt, 2),
                    _fmt_csv_float(t_surf_wk, 2),
                    _fmt_csv_float(t_surf_kt, 2),
                    _fmt_csv_float(p_wp_raw, 1),
                    _fmt_csv_float(hist.f_comp_hz[k], 1),
                ]
            )

    def _write_json(f_json: IO[str]) -> None:
        json.dump(
            primitives.to_jsonable(dict(fit_report)),
            f_json,
            indent=2,
            sort_keys=False,
            allow_nan=False,
        )

    _atomic_write_text(out_dir, csv_final, ".telemetry_5m.", _write_csv, newline="")
    _atomic_write_text(out_dir, json_final, ".fit_report.", _write_json)
    return str(csv_final), str(json_final)


def export_csv_and_report(
    export_dir: str | pathlib.Path,
    columns: Mapping[str, Sequence[float | int]],
    fit_report: Mapping[str, Any],
    lat_deg: float = building.LATITUDE_DEG,
    lon_deg: float = building.LONGITUDE_DEG,
    *,
    pv_geometry: contracts.PvGeometry | None = None,
) -> tuple[str, str]:
    """Atomically writes 31-column `telemetry_5m.csv` and `fit_report.json`.

    Uses atomic `.tmp` -> `flush()` -> `os.fsync()` -> `os.replace()` semantics
    so external sync tools never read half-written files.

    Args:
        export_dir: Target directory path.
        columns: RingBuffer telemetry column sequences.
        fit_report: Diagnostic fit report dictionary.
        lat_deg: Observer latitude in degrees North.
        lon_deg: Observer longitude in degrees East.

    Returns:
        A tuple `(csv_path, json_path)` of written file paths.
    """
    flows = fit_report.get("flow_weights_l_min")
    flow_map = flows if isinstance(flows, Mapping) else const.DEFAULT_FLOW_RATES_L_MIN

    zones_info = fit_report.get("zones", {})
    wk_raw = (
        zones_info.get("wk", {}).get("parameters_active")
        if isinstance(zones_info, Mapping)
        else None
    )
    kt_raw = (
        zones_info.get("kantoor", {}).get("parameters_active")
        if isinstance(zones_info, Mapping)
        else None
    )
    params_wk = contracts.ZoneParameters.from_dict(
        wk_raw, defaults=priors.DAY1_PRIORS_WK
    )
    params_kt = contracts.ZoneParameters.from_dict(
        kt_raw, defaults=priors.DAY1_PRIORS_KT
    )

    raw_khx = fit_report.get("k_hx_by_group_w_k")
    k_hx_map: dict[str, float] = {}
    if isinstance(raw_khx, Mapping):
        for group_name, val in raw_khx.items():
            if primitives.is_finite_float(val):
                k_hx_map[str(group_name)] = float(val)

    raw_buf = fit_report.get("buffer_offsets")
    buf_offsets = contracts.BufferSensorOffsets.from_dict(
        raw_buf, priors.DAY1_BUFFER_OFFSETS
    )

    return _write_csv_and_report(
        export_dir,
        columns,
        fit_report,
        flow_map=flow_map,
        k_hx_by_group=k_hx_map,
        buffer_offsets=buf_offsets,
        params_wk=params_wk,
        params_kt=params_kt,
        site_geometry=contracts.SiteGeometry(
            latitude_deg=lat_deg,
            longitude_deg=lon_deg,
            pv_geometry=pv_geometry,
        ),
    )


def export_engine_diagnostics(
    engine: DigitalTwinEngine,
    export_dir: str | pathlib.Path,
    columns: Mapping[str, Sequence[float | int]],
) -> tuple[str, str]:
    """Builds `fit_report` from `engine` and exports CSV + JSON to `export_dir`."""
    fit_report = engine.build_fit_report(columns)
    return _write_csv_and_report(
        export_dir,
        columns,
        fit_report,
        flow_map=engine.hydraulics.flow_rates_l_min,
        k_hx_by_group=engine.hydraulics.k_hx_by_group_w_k,
        buffer_offsets=engine.hydraulics.buffer_offsets,
        params_wk=engine.zone_runtime("wk").params,
        params_kt=engine.zone_runtime("kantoor").params,
        site_geometry=engine.site_geometry,
    )


def _redact_sensitive_keys(
    obj: Any,
    to_redact: frozenset[str] = TELEMETRY_TO_REDACT,
) -> Any:
    """Recursively redacts sensitive keys without copying flat numeric lists."""
    if isinstance(obj, Mapping):
        return {
            str(key): (
                _TELEMETRY_REDACTED
                if str(key) in to_redact
                else _redact_sensitive_keys(val, to_redact)
            )
            for key, val in obj.items()
        }
    if isinstance(obj, list):
        if not obj or all(
            item is None or isinstance(item, (bool, int, float, str)) for item in obj
        ):
            return obj
        return [_redact_sensitive_keys(item, to_redact) for item in obj]
    return obj


def _select_telemetry_row_indices(
    columns: Mapping[str, Sequence[float | int]],
    *,
    days: int | None,
    include_lts: bool,
) -> tuple[list[int], int, int]:
    """Returns `(selected_indices, lts_count, raw_count)` after snapshot filters."""
    ts_seq = columns.get("ts_utc", ())
    n_rows = len(ts_seq)
    if n_rows == 0:
        return [], 0, 0

    is_lts_all, _ = preprocessing.detect_lts_and_missing_prim_rows(columns)
    cutoff_ts: int | None = None
    if days is not None:
        cutoff_ts = int(ts_seq[-1]) - int(days) * 86_400

    selected: list[int] = []
    lts_count = 0
    raw_count = 0
    for idx in range(n_rows):
        if cutoff_ts is not None and int(ts_seq[idx]) <= cutoff_ts:
            continue
        row_is_lts = bool(is_lts_all[idx])
        if not include_lts and row_is_lts:
            continue
        selected.append(idx)
        if row_is_lts:
            lts_count += 1
        else:
            raw_count += 1
    return selected, lts_count, raw_count


def _encode_ringbuffer_binary_gzip_b64(
    columns: Mapping[str, Sequence[float | int]],
    selected_indices: Sequence[int],
    *,
    total_ringbuffer_rows: int,
    lts_row_count: int,
    raw_row_count: int,
) -> dict[str, Any]:
    """Packs selected 60-column RingBuffer rows as little-endian u32/f32 gzip+b64."""
    ts_seq = columns.get("ts_utc", ())
    n_source = len(ts_seq)
    row_count = len(selected_indices)
    take_all = row_count == n_source

    parts: list[bytes] = []
    for col in const.RINGBUFFER_INT_COLS:
        seq = columns.get(col, ())
        arr_i = array(
            "I",
            (int(v) & 0xFFFFFFFF for v in seq)
            if take_all
            else (int(seq[i]) & 0xFFFFFFFF for i in selected_indices),
        )
        if sys.byteorder != "little":
            arr_i.byteswap()
        parts.append(arr_i.tobytes())

    for col in const.RINGBUFFER_FLOAT_COLS:
        seq = columns.get(col, ())
        arr_f = array(
            "f",
            (float(v) for v in seq)
            if take_all
            else (float(seq[i]) for i in selected_indices),
        )
        if sys.byteorder != "little":
            arr_f.byteswap()
        parts.append(arr_f.tobytes())

    raw_bytes = b"".join(parts)
    compressed = gzip.compress(raw_bytes, compresslevel=TELEMETRY_SNAPSHOT_GZIP_LEVEL)
    crc32_val = zlib.crc32(compressed) & 0xFFFFFFFF
    oldest_ts_utc = int(ts_seq[selected_indices[0]]) if row_count > 0 else 0
    latest_ts_utc = int(ts_seq[selected_indices[-1]]) if row_count > 0 else 0

    return {
        "encoding": TELEMETRY_RINGBUFFER_ENCODING,
        "int_columns": list(const.RINGBUFFER_INT_COLS),
        "float_columns": list(const.RINGBUFFER_FLOAT_COLS),
        "row_count": row_count,
        "total_ringbuffer_rows": int(total_ringbuffer_rows),
        "lts_row_count": int(lts_row_count),
        "raw_row_count": int(raw_row_count),
        "oldest_ts_utc": oldest_ts_utc,
        "latest_ts_utc": latest_ts_utc,
        "raw_nbytes": len(raw_bytes),
        "compressed_nbytes": len(compressed),
        "crc32": crc32_val,
        "data_gzip_b64": base64.b64encode(compressed).decode("ascii"),
    }


def _encode_episode_bank_gzip_b64(episode_bank: Any) -> dict[str, Any]:
    """Sanitizes, redacts, and gzip+base64-encodes a `SeasonalEpisodeBank` dict."""
    cleaned = _redact_sensitive_keys(primitives.to_jsonable(episode_bank))
    raw_bytes = json.dumps(cleaned, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    compressed = gzip.compress(raw_bytes, compresslevel=TELEMETRY_SNAPSHOT_GZIP_LEVEL)
    crc32_val = zlib.crc32(compressed) & 0xFFFFFFFF
    return {
        "encoding": TELEMETRY_EPISODE_BANK_ENCODING,
        "raw_nbytes": len(raw_bytes),
        "compressed_nbytes": len(compressed),
        "crc32": crc32_val,
        "data_gzip_b64": base64.b64encode(compressed).decode("ascii"),
    }


def encode_telemetry_snapshot(
    *,
    columns: Mapping[str, Sequence[float | int]],
    total_ringbuffer_rows: int,
    flow_rates_l_min: Mapping[str, float],
    engine_state: Mapping[str, Any],
    episode_bank: Any,
    captured_at_utc: int,
    days: int | None = None,
    include_lts: bool = True,
    include_episode_bank: bool = True,
) -> dict[str, Any]:
    """Builds a PII-free, compressed RingBuffer + engine telemetry snapshot.

    Args:
        columns: Chronological RingBuffer column dictionary.
        total_ringbuffer_rows: Total valid rows stored in the RingBuffer.
        flow_rates_l_min: Active manifold rotameter flow rates [L/min].
        engine_state: `DigitalTwinEngine.to_state_dict()` without `episode_bank`.
        episode_bank: Optional serialized `SeasonalEpisodeBank` dict.
        captured_at_utc: Snapshot capture timestamp as UTC epoch [s].
        days: Optional trailing day window (`1..RINGBUFFER_DAYS`).
        include_lts: Whether to retain LTS backfill rows.
        include_episode_bank: Whether to include compressed `episode_bank`.

    Returns:
        Strict JSON-serializable snapshot dictionary suitable for HA action
        responses.
    """
    selected, lts_count, raw_count = _select_telemetry_row_indices(
        columns, days=days, include_lts=include_lts
    )
    ringbuffer_payload = _encode_ringbuffer_binary_gzip_b64(
        columns,
        selected,
        total_ringbuffer_rows=total_ringbuffer_rows,
        lts_row_count=lts_count,
        raw_row_count=raw_count,
    )
    clean_flows = {
        str(group): float(rate)
        for group, rate in flow_rates_l_min.items()
        if not isinstance(rate, bool) and math.isfinite(float(rate))
    }
    clean_engine_state = _redact_sensitive_keys(primitives.to_jsonable(engine_state))
    episode_bank_payload = (
        _encode_episode_bank_gzip_b64(episode_bank)
        if include_episode_bank and episode_bank is not None
        else None
    )
    return {
        "schema_version": TELEMETRY_SNAPSHOT_SCHEMA_VERSION,
        "integration_version": const.VERSION,
        "captured_at_utc": int(captured_at_utc),
        "filters": {
            "days": days,
            "include_lts": bool(include_lts),
            "include_episode_bank": bool(include_episode_bank),
        },
        "ringbuffer": ringbuffer_payload,
        "flow_rates_l_min": clean_flows,
        "engine_state": clean_engine_state,
        "episode_bank": episode_bank_payload,
    }
