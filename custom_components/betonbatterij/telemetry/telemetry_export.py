"""Diagnostic CSV/JSON export and compressed telemetry snapshot wire codec.

Owns atomic Syncthing-safe disk export of the 31-column `telemetry_5m.csv` and
`fit_report.json` diagnostic artifacts (`CSV_EXPORT_COLUMNS`,
`export_csv_and_report`, `export_engine_diagnostics`) plus PII-free gzip+base64
telemetry snapshot encoding/decoding for the `get_telemetry_snapshot` action.
"""

from __future__ import annotations

import base64
import binascii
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
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from custom_components.betonbatterij import const

from ..domain import (
    contracts,
    primitives,
)
from ..domain.physics import building
from ..domain.twin import (
    preprocessing,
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


def _fmt_csv_float(val: float | None, decimals: int = 3) -> str:
    """Formats a finite float to `decimals` places, or `""` when missing."""
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.{decimals}f}"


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
    out_dir = pathlib.Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_final = out_dir / "telemetry_5m.csv"
    json_final = out_dir / "fit_report.json"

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
    k_hx_map.setdefault("wk", params_wk.k_hx_w_k)
    k_hx_map.setdefault("kantoor", params_kt.k_hx_w_k)

    raw_buf = (
        fit_report.get("buffer_offsets") if isinstance(fit_report, Mapping) else None
    )
    buf_offsets = contracts.BufferSensorOffsets.from_dict(
        raw_buf, priors.DAY1_BUFFER_OFFSETS
    )

    hist = preprocessing.preprocess_history_columns(
        columns,
        flow_rates_l_min=flow_map,
        k_hx_by_group=k_hx_map,
        eta_ac_ref=params_kt.eta_ac,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        buffer_offsets=buf_offsets,
        pv_geometry=pv_geometry,
    )

    n = hist.n_rows
    t_floor_wk_seq = columns.get("t_floor_wk_c", ())
    t_floor_kt_seq = columns.get("t_floor_kt_c", ())
    q_fh_wk_seq = columns.get("q_fh_wk_w", ())
    t_hind_wk_seq = columns.get("t_hind6h_wk_c", ())
    t_hind_kt_seq = columns.get("t_hind6h_kt_c", ())
    p_wp_raw_seq = columns.get("p_wp_raw_el_w", ())

    csv_tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_dir,
            prefix=".telemetry_5m.",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as f_csv:
            csv_tmp_path = f_csv.name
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
                    float(q_fh_wk_seq[k])
                    if k < len(q_fh_wk_seq)
                    else hist.q_fh_wk_hyd_w[k]
                )
                t_hind_wk = (
                    float(t_hind_wk_seq[k]) if k < len(t_hind_wk_seq) else math.nan
                )
                t_hind_kt = (
                    float(t_hind_kt_seq[k]) if k < len(t_hind_kt_seq) else math.nan
                )
                p_wp_raw = (
                    float(p_wp_raw_seq[k])
                    if k < len(p_wp_raw_seq)
                    and primitives.is_finite_float(p_wp_raw_seq[k])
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
            f_csv.flush()
            os.fsync(f_csv.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(csv_tmp_path, 0o644)
        os.replace(csv_tmp_path, csv_final)
    except BaseException:
        if csv_tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(csv_tmp_path)
        raise

    json_tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_dir,
            prefix=".fit_report.",
            suffix=".tmp",
            delete=False,
        ) as f_json:
            json_tmp_path = f_json.name
            json.dump(
                primitives.to_jsonable(dict(fit_report)),
                f_json,
                indent=2,
                sort_keys=False,
                allow_nan=False,
            )
            f_json.flush()
            os.fsync(f_json.fileno())
        if os.name == "posix":
            with contextlib.suppress(OSError):
                os.chmod(json_tmp_path, 0o644)
        os.replace(json_tmp_path, json_final)
    except BaseException:
        if json_tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(json_tmp_path)
        raise

    return str(csv_final), str(json_final)


def export_engine_diagnostics(
    engine: DigitalTwinEngine,
    export_dir: str | pathlib.Path,
    columns: Mapping[str, Sequence[float | int]],
) -> tuple[str, str]:
    """Builds `fit_report` from `engine` and exports CSV + JSON to `export_dir`."""
    fit_report = engine.build_fit_report(columns)
    return export_csv_and_report(
        export_dir,
        columns,
        fit_report,
        lat_deg=engine.latitude_deg,
        lon_deg=engine.longitude_deg,
        pv_geometry=engine.pv_geometry,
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


def _decode_gzip_b64_blob(
    section: Mapping[str, Any],
    *,
    expected_encoding: str,
    label: str,
) -> tuple[bytes, int]:
    """Validates and decompresses a gzip+base64 payload section."""
    if section.get("encoding") != expected_encoding:
        raise ValueError(
            f"Unsupported {label} encoding: {section.get('encoding')!r} "
            f"(expected {expected_encoding!r})"
        )
    b64_str = section.get("data_gzip_b64")
    if not isinstance(b64_str, str):
        raise ValueError(f"{label}.data_gzip_b64 must be an ASCII string")
    try:
        compressed = base64.b64decode(b64_str.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as err:
        raise ValueError(f"Invalid base64 in {label}.data_gzip_b64") from err

    expected_crc = int(section["crc32"]) & 0xFFFFFFFF
    actual_crc = zlib.crc32(compressed) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"CRC32 mismatch on {label}: "
            f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )
    try:
        raw_bytes = gzip.decompress(compressed)
    except (OSError, EOFError, zlib.error) as err:
        raise ValueError(f"Corrupt gzip stream in {label}") from err

    expected_raw_nbytes = int(section["raw_nbytes"])
    if len(raw_bytes) != expected_raw_nbytes:
        raise ValueError(
            f"Decompressed byte length mismatch on {label}: "
            f"expected {expected_raw_nbytes}, got {len(raw_bytes)}"
        )
    return raw_bytes, len(compressed)


def decode_telemetry_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Decodes a `betonbatterij.get_telemetry_snapshot` response to Python data.

    Restores bit-exact 60-column `RingBuffer` lists (`uint32` + IEEE-754
    `float32`, preserving `NaN`) and optional `SeasonalEpisodeBank` dict ready
    to pass directly into `DigitalTwinEngine.load_state_dict(...)` and
    `DigitalTwinEngine.run_calibration(...)`.

    Args:
        snapshot: Response mapping returned by
            `betonbatterij.get_telemetry_snapshot`.

    Returns:
        Decoded dictionary containing `columns`, `flow_rates_l_min`,
        `engine_state`, `episode_bank`, `ringbuffer_meta`, and metadata.

    Raises:
        ValueError: If schema version, encoding, CRC32, or byte sizes fail.
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError("Telemetry snapshot payload must be a mapping")
    if snapshot.get("schema_version") != TELEMETRY_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported telemetry snapshot schema_version: "
            f"{snapshot.get('schema_version')!r}"
        )

    rb_section = snapshot.get("ringbuffer")
    if not isinstance(rb_section, Mapping):
        raise ValueError("Missing 'ringbuffer' section in telemetry snapshot")

    raw_bytes, compressed_nbytes = _decode_gzip_b64_blob(
        rb_section,
        expected_encoding=TELEMETRY_RINGBUFFER_ENCODING,
        label="ringbuffer",
    )
    int_cols = [str(c) for c in rb_section["int_columns"]]
    float_cols = [str(c) for c in rb_section["float_columns"]]
    row_count = int(rb_section["row_count"])
    if row_count < 0:
        raise ValueError(f"Invalid negative row_count: {row_count}")

    bytes_per_col = row_count * 4
    expected_total = (len(int_cols) + len(float_cols)) * bytes_per_col
    if len(raw_bytes) != expected_total:
        raise ValueError(
            f"Ringbuffer byte size mismatch: expected {expected_total}, "
            f"got {len(raw_bytes)}"
        )

    columns: dict[str, list[float | int]] = {}
    offset = 0
    for col in int_cols:
        arr_i = array("I")
        arr_i.frombytes(raw_bytes[offset : offset + bytes_per_col])
        if sys.byteorder != "little":
            arr_i.byteswap()
        out_i: list[float | int] = list(arr_i)
        columns[col] = out_i
        offset += bytes_per_col

    for col in float_cols:
        arr_f = array("f")
        arr_f.frombytes(raw_bytes[offset : offset + bytes_per_col])
        if sys.byteorder != "little":
            arr_f.byteswap()
        out_f: list[float | int] = list(arr_f)
        columns[col] = out_f
        offset += bytes_per_col

    ep_section = snapshot.get("episode_bank")
    decoded_episode_bank: dict[str, Any] | None = None
    if ep_section is not None:
        if not isinstance(ep_section, Mapping):
            raise ValueError("Invalid 'episode_bank' section in telemetry snapshot")
        ep_raw, _ = _decode_gzip_b64_blob(
            ep_section,
            expected_encoding=TELEMETRY_EPISODE_BANK_ENCODING,
            label="episode_bank",
        )
        try:
            decoded_ep = json.loads(ep_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            raise ValueError("Corrupt JSON in episode_bank payload") from err
        if not isinstance(decoded_ep, dict):
            raise ValueError("Decoded episode_bank payload must be a JSON object")
        decoded_episode_bank = decoded_ep

    return {
        "schema_version": TELEMETRY_SNAPSHOT_SCHEMA_VERSION,
        "integration_version": str(snapshot.get("integration_version", "")),
        "captured_at_utc": int(snapshot.get("captured_at_utc", 0)),
        "filters": dict(snapshot.get("filters") or {}),
        "ringbuffer_meta": {
            "row_count": row_count,
            "total_ringbuffer_rows": int(
                rb_section.get("total_ringbuffer_rows", row_count)
            ),
            "lts_row_count": int(rb_section.get("lts_row_count", 0)),
            "raw_row_count": int(rb_section.get("raw_row_count", 0)),
            "oldest_ts_utc": int(rb_section.get("oldest_ts_utc", 0)),
            "latest_ts_utc": int(rb_section.get("latest_ts_utc", 0)),
            "raw_nbytes": len(raw_bytes),
            "compressed_nbytes": compressed_nbytes,
        },
        "columns": columns,
        "flow_rates_l_min": dict(snapshot.get("flow_rates_l_min") or {}),
        "engine_state": dict(snapshot.get("engine_state") or {}),
        "episode_bank": decoded_episode_bank,
    }
