"""Offline calibration diagnostic CLI for BetonBatterij telemetry snapshots.

Decodes a compressed JSON snapshot returned by Home Assistant service
`betonbatterij.get_telemetry_snapshot`, audits LTS/raw split, SeasonalEpisodeBank
health, and raw-tail sensor coverage, and reproduces
`pipeline.run_calibration(eng, columns, mode="manual", episode_bank=bank)`
offline using exclusively public `custom_components.betonbatterij.domain` APIs.

Also exposes `load_snapshot()` and `build_engine()` so ad-hoc scratch scripts
can reuse verified snapshot decoding without duplicating boilerplate. Strictly
read-only with respect to the repository and contains zero site-specific data.
"""

from __future__ import annotations

import argparse
import array
import base64
import datetime
import gzip
import json
import math
import sys
import time
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from custom_components.betonbatterij import const  # noqa: E402
from custom_components.betonbatterij.domain import contracts  # noqa: E402
from custom_components.betonbatterij.domain.calibration import (  # noqa: E402
    episode_bank,
    pipeline,
    preprocessing,
)
from custom_components.betonbatterij.domain.twin import (  # noqa: E402
    engine,
    priors,
)

KEY_EXOGENOUS_COLUMNS: tuple[str, ...] = (
    "u_pump_sec",
    "u_eff_bg",
    "u_eff_kantoor",
    "p_prim_th_w",
    "f_comp_hz",
    "p_el_ac_kt_w",
    "p_desk_kt_w",
    "pir_occ_kt",
    "p_pv_w",
    "screen_small_pos",
    "screen_large_pos",
    "t_bg_sup_c",
    "t_bg_ret_c",
    "t_floor_surf_meas_wk_c",
)


def _unwrap_service_response(payload: Any) -> dict[str, Any]:
    """Unwraps MCP or direct JSON wrappers around `service_response`."""
    cur = payload
    if isinstance(cur, list) and cur:
        cur = cur[0]
    if isinstance(cur, dict) and isinstance(cur.get("text"), str):
        cur = json.loads(cur["text"])
    if isinstance(cur, dict) and isinstance(cur.get("result"), dict):
        cur = cur["result"]
    if isinstance(cur, dict) and isinstance(cur.get("service_response"), dict):
        cur = cur["service_response"]
    if not isinstance(cur, dict) or "ringbuffer" not in cur:
        raise ValueError("Snapshot JSON does not contain a 'ringbuffer' payload.")
    return cur


def _decode_gzip_b64(
    encoded: str,
    expected_crc32: int | None,
    *,
    label: str,
) -> bytes:
    """Base64-decodes, verifies optional compressed CRC32, and gunzips bytes."""
    comp = base64.b64decode(encoded)
    if expected_crc32 is not None:
        actual = zlib.crc32(comp) & 0xFFFFFFFF
        if actual != (int(expected_crc32) & 0xFFFFFFFF):
            raise ValueError(
                f"{label} CRC32 mismatch: expected {expected_crc32}, got {actual}"
            )
    return gzip.decompress(comp)


def load_snapshot(
    path: Path,
) -> tuple[dict[str, Any], dict[str, list[Any]], dict[str, Any] | None]:
    """Loads and decodes a `betonbatterij.get_telemetry_snapshot` JSON file."""
    sr = _unwrap_service_response(json.loads(path.read_text(encoding="utf-8")))
    rb = sr["ringbuffer"]
    n_rows = int(rb["row_count"])
    int_cols = list(rb["int_columns"])
    flt_cols = list(rb["float_columns"])
    raw_bytes = _decode_gzip_b64(
        rb["data_gzip_b64"], rb.get("crc32"), label="ringbuffer"
    )
    expected_nbytes = (len(int_cols) + len(flt_cols)) * n_rows * 4
    if len(raw_bytes) != expected_nbytes:
        raise ValueError(
            f"RingBuffer byte length mismatch: expected {expected_nbytes}, "
            f"got {len(raw_bytes)}"
        )

    columns: dict[str, list[Any]] = {}
    offset = 0
    for col in int_cols:
        arr_i = array.array("I")
        arr_i.frombytes(raw_bytes[offset : offset + 4 * n_rows])
        if sys.byteorder != "little":
            arr_i.byteswap()
        columns[col] = list(arr_i)
        offset += 4 * n_rows
    for col in flt_cols:
        arr_f = array.array("f")
        arr_f.frombytes(raw_bytes[offset : offset + 4 * n_rows])
        if sys.byteorder != "little":
            arr_f.byteswap()
        columns[col] = list(arr_f)
        offset += 4 * n_rows

    eb_dict: dict[str, Any] | None = None
    eb_raw = sr.get("episode_bank")
    if isinstance(eb_raw, dict) and eb_raw.get("data_gzip_b64"):
        eb_bytes = _decode_gzip_b64(
            eb_raw["data_gzip_b64"], eb_raw.get("crc32"), label="episode_bank"
        )
        eb_dict = json.loads(eb_bytes.decode("utf-8"))

    return sr, columns, eb_dict


def build_engine(
    sr: Mapping[str, Any], eb_dict: dict[str, Any] | None
) -> tuple[engine.DigitalTwinEngine, episode_bank.SeasonalEpisodeBank | None]:
    """Reconstructs a `DigitalTwinEngine` and optional `SeasonalEpisodeBank`."""
    state = dict(sr["engine_state"])
    eng = engine.DigitalTwinEngine.from_state_dict(
        state, flow_rates_l_min=sr["flow_rates_l_min"]
    )
    bank = (
        episode_bank.SeasonalEpisodeBank.from_dict(eb_dict)
        if eb_dict is not None
        else None
    )
    return eng, bank


def _fmt_utc(ts_utc: int) -> str:
    """Formats a Unix UTC timestamp as `YYYY-MM-DD HH:MM UTC`."""
    return datetime.datetime.fromtimestamp(ts_utc, tz=datetime.UTC).strftime(
        "%Y-%m-%d %H:%M UTC"
    )


def _bound_hits_for_params(
    zone: contracts.ZoneId, params: contracts.ZoneParameters
) -> list[str]:
    """Returns active box-bound hits for `params` (including rejected candidates)."""
    bounds = priors.PARAM_BOUNDS_WK if zone == "wk" else priors.PARAM_BOUNDS_KT
    hits: list[str] = []
    for name, b in bounds.items():
        if not hasattr(params, name):
            continue
        val = float(getattr(params, name))
        tol = 1e-3 * (b.upper - b.lower)
        if val <= b.lower + tol:
            hits.append(f"{name}<=LOWER({b.lower:g})")
        elif val >= b.upper - tol:
            hits.append(f"{name}>=UPPER({b.upper:g})")
    return hits


def _print_column_coverage(
    columns: Mapping[str, Sequence[float | int]], raw_start: int
) -> None:
    """Prints finite counts and summary stats for key columns in the raw tail."""
    print("\n=== RAW TAIL COLUMN COVERAGE ===")
    n_total = len(columns["ts_utc"])
    n_tail = max(0, n_total - raw_start)
    for col in KEY_EXOGENOUS_COLUMNS:
        seq = columns.get(col)
        if seq is None:
            print(f"  {col:24s}: MISSING")
            continue
        tail = seq[raw_start:]
        fin = [float(v) for v in tail if math.isfinite(float(v))]
        if not fin:
            print(f"  {col:24s}: fin=   0/{n_tail:4d} (all NaN)")
            continue
        nz = sum(1 for v in fin if abs(v) > 1e-4)
        mean_v = sum(fin) / len(fin)
        print(
            f"  {col:24s}: fin={len(fin):4d}/{n_tail:4d} nz={nz:4d} "
            f"min={min(fin):8.2f} max={max(fin):8.2f} mean={mean_v:7.2f}"
        )


def _format_metric_line(
    label: str,
    mb: contracts.RegimeHindcastMetrics | None,
    ma: contracts.RegimeHindcastMetrics | None,
) -> str | None:
    """Formats a before->after regime metric comparison line."""
    if mb is None or ma is None or (mb.n_windows == 0 and ma.n_windows == 0):
        return None
    jb = mb.j_eval_c if mb.j_eval_c is not None else float("nan")
    ja = ma.j_eval_c if ma.j_eval_c is not None else float("nan")
    rb = mb.rmse_end_c if mb.rmse_end_c is not None else float("nan")
    ra = ma.rmse_end_c if ma.rmse_end_c is not None else float("nan")
    bb = mb.bias_end_c if mb.bias_end_c is not None else float("nan")
    ba = ma.bias_end_c if ma.bias_end_c is not None else float("nan")
    return (
        f"  {label:18s} (n={mb.n_windows:3d}->{ma.n_windows:3d}): "
        f"J {jb:.4f}->{ja:.4f} ({ja - jb:+.4f}) | "
        f"RMSE {rb:.4f}->{ra:.4f} ({ra - rb:+.4f}) | "
        f"bias {bb:+.3f}->{ba:+.3f}"
    )


def run_summary(
    sr: Mapping[str, Any],
    columns: Mapping[str, Sequence[float | int]],
    eb_dict: dict[str, Any] | None,
) -> None:
    """Runs full offline calibration reproduction and prints diagnostic summary."""
    ts = columns["ts_utc"]
    n_rows = len(ts)
    is_lts, miss_prim = preprocessing.detect_lts_and_missing_prim_rows(columns)
    n_lts_flag = sum(1 for fl in columns["flags"] if int(fl) & const.FLAG_LTS_BACKFILL)
    n_lts_det = sum(1 for flag in is_lts if flag)
    n_miss = sum(1 for flag in miss_prim if flag)
    raw_start = max((i for i, flag in enumerate(is_lts) if flag), default=-1) + 1
    train_end = preprocessing.compute_train_holdout_split(columns, is_lts_row=is_lts)
    train_raw = sum(1 for flag in is_lts[:train_end] if not flag)
    hold_raw = sum(1 for flag in is_lts[train_end:] if not flag)

    print(
        f"=== SNAPSHOT (schema={sr.get('schema_version')}, "
        f"version={sr.get('integration_version')}, rows={n_rows}) ==="
    )
    print(f"  Span:       {_fmt_utc(int(ts[0]))} -> {_fmt_utc(int(ts[-1]))}")
    print(
        f"  LTS detect: flag={n_lts_flag}, detected={n_lts_det} "
        f"({n_lts_det / 288:.1f}d), missing_prim={n_miss} ({n_miss / 288:.1f}d)"
    )
    print(
        f"  Split:      train_end={train_end} ({_fmt_utc(int(ts[train_end]))}) | "
        f"train_raw={train_raw / 288:.1f}d | holdout={(n_rows - train_end) / 288:.1f}d "
        f"(raw={hold_raw / 288:.1f}d)"
    )

    if eb_dict is not None:
        print("\n=== SEASONAL EPISODE BANK (SAVED -> RELOADED) ===")
        bank = episode_bank.SeasonalEpisodeBank.from_dict(eb_dict)
        buckets = eb_dict.get("buckets", {})
        for z_id in ("wk", "kantoor"):
            zone_typed: contracts.ZoneId = "wk" if z_id == "wk" else "kantoor"
            saved_z = buckets.get(z_id, {})
            regs = (
                ("night", "heat", "solar")
                if z_id == "wk"
                else ("night", "heat", "solar", "ac")
            )
            parts = [
                f"{r}:{len(saved_z.get(r, []))}->{len(bank.get_episodes(zone_typed, r))}"
                for r in regs
            ]
            print(f"  {z_id.upper()}: " + ", ".join(parts))

    _print_column_coverage(columns, raw_start)

    eng, bank = build_engine(sr, eb_dict)
    t0 = time.perf_counter()
    res = pipeline.run_calibration(eng, columns, mode="manual", episode_bank=bank)
    elapsed = time.perf_counter() - t0
    print(f"\n=== OFFLINE CALIBRATION RESULT ({elapsed:.2f}s) ===")
    print(
        f"  accepted_any={res['accepted_any']} "
        f"(wk={res['accepted_wk']}, kantoor={res['accepted_kantoor']})"
    )

    for z_key in ("wk", "kantoor"):
        zone_typed = "wk" if z_key == "wk" else "kantoor"
        out: contracts.CalibrationZoneOutcome = res[f"outcome_{z_key}"]
        po = out.params_old
        pc = out.params_candidate
        hits = _bound_hits_for_params(zone_typed, pc)
        print(f"\n--- ZONE {z_key.upper()} (accepted={out.accepted}) ---")
        print(f"  reason:      {out.reason}")
        print(
            f"  old:         cf={po.c_floor_wh_k:.0f} rfh={po.r_fh_k_kw:.3f} "
            f"hl={po.h_loss_w_k:.2f} asol={po.a_sol_m2:.3f} "
            f"khx={po.k_hx_w_k:.1f} eta_ac={po.eta_ac:.2f}"
        )
        print(
            f"  candidate:   cf={pc.c_floor_wh_k:.0f} rfh={pc.r_fh_k_kw:.3f} "
            f"hl={pc.h_loss_w_k:.2f} asol={pc.a_sol_m2:.3f} "
            f"khx={pc.k_hx_w_k:.1f} eta_ac={pc.eta_ac:.2f}"
        )
        print(f"  cand_bounds: {hits or ['none']}")
        ov_line = _format_metric_line(
            "overall_6h", out.holdout_before.overall_6h, out.holdout_after.overall_6h
        )
        if ov_line:
            print(ov_line)
        for reg in (
            "night_cooling",
            "heating_and_coast",
            "sunny_afternoon",
            "airco_heating_1h",
        ):
            line = _format_metric_line(
                reg,
                out.holdout_before.by_regime.get(reg),
                out.holdout_after.by_regime.get(reg),
            )
            if line:
                print(line)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Offline BetonBatterij calibration reproduction and audit."
    )
    parser.add_argument(
        "--snapshot", required=True, type=Path, help="Path to snapshot JSON file"
    )
    args = parser.parse_args(argv)
    sr, columns, eb_dict = load_snapshot(args.snapshot)
    run_summary(sr, columns, eb_dict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
