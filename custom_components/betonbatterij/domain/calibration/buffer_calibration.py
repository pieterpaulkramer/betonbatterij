"""Stationary 0 Hz sniffing calibration for 1-Wire buffer tank sensor offsets.

Identifies well-mixed primary-pump sniffing windows to estimate additive
correction offsets for the 200 L buffer tank top and bottom temperature sensors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from custom_components.betonbatterij import const

from .. import (
    contracts,
    primitives,
)
from ..twin import priors

_SNIFFING_CONSEC_STEPS: int = 4  # 4 * 5 min = 20 min mixed 0 Hz equilibration.
_SNIFFING_MIN_SAMPLES: int = 6

_SNIFFING_EXCLUDE_FLAGS: int = (
    const.FLAG_LTS_BACKFILL
    | const.FLAG_GAP_BRIDGED
    | const.FLAG_DHW_TANK
    | const.FLAG_DEFROST_WP
    | const.FLAG_Z1_OFF_HARVEST
)


def _trimmed_mean(
    samples: Sequence[float],
    trim_fraction: float = 0.20,
) -> float:
    """Computes a symmetric two-sided trimmed mean over `samples`."""
    ordered = sorted(float(v) for v in samples)
    n_vals = len(ordered)
    k_trim = min((n_vals - 1) // 2, int(n_vals * trim_fraction))
    core = ordered[k_trim : n_vals - k_trim]
    return sum(core) / float(len(core))


def calibrate_buffer_sensor_offsets(
    columns: Mapping[str, Sequence[float | int]],
    current_offsets: contracts.BufferSensorOffsets = priors.DAY1_BUFFER_OFFSETS,
    is_lts_row: Sequence[bool] | None = None,
) -> contracts.BufferSensorOffsets:
    """Calibrates 1-Wire buffer sensor offsets on stationary `0 Hz` sniffing.

    Identifies steps `k` preceded by at least 20 minutes (`4` consecutive 5-min
    windows) of stationary `0 Hz` primary-pump sniffing (`v_prim >= 12 L/min`,
    secondary floor pump off, `|t_wp_out - t_wp_in| <= 0.50 °C`) where the 200 L
    buffer tank is thoroughly mixed to `0.5 * (t_wp_out + t_wp_in)`.

    Args:
        columns: RingBuffer column sequences.
        current_offsets: Fallback `BufferSensorOffsets` returned when fewer than
            6 clean stationary sniffing steps are available.
        is_lts_row: Optional boolean mask identifying LTS backfill rows.

    Returns:
        Calibrated `BufferSensorOffsets` clamped to
        `[BUF_SENSOR_OFFSET_MIN_C, BUF_SENSOR_OFFSET_MAX_C]`.
    """
    f_comp_seq = columns.get("f_comp_hz")
    u_pump_seq = columns.get("u_pump_sec")
    v_prim_seq = columns.get("v_prim_l_min")
    wp_out_seq = columns.get("t_wp_out_c")
    wp_in_seq = columns.get("t_wp_in_c")
    top_e_seq = columns.get("t_buf_top_end_c")
    top_s_seq = columns.get("t_buf_top_start_c", top_e_seq)
    bot_e_seq = columns.get("t_buf_bot_end_c")
    bot_s_seq = columns.get("t_buf_bot_start_c", bot_e_seq)

    if (
        f_comp_seq is None
        or u_pump_seq is None
        or v_prim_seq is None
        or wp_out_seq is None
        or wp_in_seq is None
        or top_e_seq is None
        or top_s_seq is None
        or bot_e_seq is None
        or bot_s_seq is None
    ):
        return current_offsets

    flags_seq = columns.get("flags")
    lengths = [
        len(f_comp_seq),
        len(u_pump_seq),
        len(v_prim_seq),
        len(wp_out_seq),
        len(wp_in_seq),
        len(top_e_seq),
        len(top_s_seq),
        len(bot_e_seq),
        len(bot_s_seq),
    ]
    if flags_seq is not None:
        lengths.append(len(flags_seq))
    if "ts_utc" in columns:
        lengths.append(len(columns["ts_utc"]))
    n = min(lengths)
    if n < _SNIFFING_CONSEC_STEPS:
        return current_offsets

    top_samples: list[float] = []
    bot_samples: list[float] = []
    consec_ok = 0

    for k in range(n):
        if is_lts_row is not None and k < len(is_lts_row) and is_lts_row[k]:
            consec_ok = 0
            continue
        if flags_seq is not None:
            raw_fl = flags_seq[k]
            if (
                not primitives.is_finite_float(raw_fl)
                or (int(raw_fl) & _SNIFFING_EXCLUDE_FLAGS) != 0
            ):
                consec_ok = 0
                continue

        raw_hz = f_comp_seq[k]
        raw_up = u_pump_seq[k]
        raw_vp = v_prim_seq[k]
        raw_wpo = wp_out_seq[k]
        raw_wpi = wp_in_seq[k]
        if not (
            primitives.is_finite_float(raw_hz)
            and primitives.is_finite_float(raw_up)
            and primitives.is_finite_float(raw_vp)
            and primitives.is_finite_float(raw_wpo)
            and primitives.is_finite_float(raw_wpi)
        ):
            consec_ok = 0
            continue

        f_hz = float(raw_hz)
        u_pump = float(raw_up)
        v_prim = float(raw_vp)
        t_wpo = float(raw_wpo)
        t_wpi = float(raw_wpi)
        if not (
            0.0 <= f_hz <= 0.5
            and 0.0 <= u_pump <= 0.02
            and v_prim >= 12.0
            and 15.0 <= t_wpo <= 40.0
            and 15.0 <= t_wpi <= 40.0
            and abs(t_wpo - t_wpi) <= 0.50
        ):
            consec_ok = 0
            continue

        consec_ok += 1
        if consec_ok < _SNIFFING_CONSEC_STEPS:
            continue

        raw_ts = top_s_seq[k]
        raw_te = top_e_seq[k]
        raw_bs = bot_s_seq[k]
        raw_be = bot_e_seq[k]
        if not (
            primitives.is_finite_float(raw_ts)
            and primitives.is_finite_float(raw_te)
            and primitives.is_finite_float(raw_bs)
            and primitives.is_finite_float(raw_be)
        ):
            continue

        top_start = float(raw_ts)
        top_end = float(raw_te)
        bot_start = float(raw_bs)
        bot_end = float(raw_be)
        if not (
            12.0 <= top_start <= 45.0
            and 12.0 <= top_end <= 45.0
            and 12.0 <= bot_start <= 45.0
            and 12.0 <= bot_end <= 45.0
            and abs(top_end - top_start) <= 0.25
            and abs(bot_end - bot_start) <= 0.25
        ):
            continue

        t_ref = 0.5 * (t_wpo + t_wpi)
        top_samples.append(t_ref - 0.5 * (top_start + top_end))
        bot_samples.append(t_ref - 0.5 * (bot_start + bot_end))

    if len(top_samples) < _SNIFFING_MIN_SAMPLES:
        return current_offsets

    top_off = max(
        priors.BUF_SENSOR_OFFSET_MIN_C,
        min(priors.BUF_SENSOR_OFFSET_MAX_C, _trimmed_mean(top_samples)),
    )
    bot_off = max(
        priors.BUF_SENSOR_OFFSET_MIN_C,
        min(priors.BUF_SENSOR_OFFSET_MAX_C, _trimmed_mean(bot_samples)),
    )
    return contracts.BufferSensorOffsets(
        buf_top_offset_c=top_off,
        buf_bot_offset_c=bot_off,
    )
