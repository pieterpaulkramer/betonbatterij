"""Pure-Python solar forecast Wh-to-W disaggregation, fallback, and caching.

Owns Kasten-Czeplak cloud-cover PV synthesis, clear-sky POA disaggregation of
multi-quarter Wh energy buckets to 15-minute UTC power slots, and solar cache
merging. Pure Python (`"requirements": []`) with zero `homeassistant.*`,
`numpy`, or `scipy` imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .. import (
    primitives,
    time_utils,
)
from ..control_contracts import (
    DT_PLAN_S,
    ForecastCacheSnapshot,
    SolarSource,
)
from ..physics import solar_geometry

_DEFAULT_CLOUD_COVER_FRAC: float = 0.50


def _clear_sky_poa_at(
    ts_utc: int,
    lat_deg: float,
    lon_deg: float,
    pv_tilt_deg: float,
    pv_azimuth_deg: float,
) -> float:
    solar_elevation_deg, solar_azimuth_deg = solar_geometry.solar_position(
        ts_utc,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
    )
    return solar_geometry.clear_sky_poa_wm2(
        solar_elevation_deg,
        solar_azimuth_deg,
        tilt_deg=pv_tilt_deg,
        panel_az_deg=pv_azimuth_deg,
    )


def kasten_czeplak_pv_fallback_w(
    ts_mid_utc: int,
    cloud_cover_frac: float,
    *,
    lat_deg: float = solar_geometry.LATITUDE_DEG,
    lon_deg: float = solar_geometry.LONGITUDE_DEG,
    pv_peak_kwp: float = solar_geometry.PV_PEAK_KWP,
    pv_tilt_deg: float = solar_geometry.PV_TILT_DEG,
    pv_azimuth_deg: float = solar_geometry.PV_AZIMUTH_DEG,
) -> float:
    """Synthesizes PV roof power [W] via `P_peak * I_clear * (1 - 0.75 * c^3.4)`."""
    clear_sky_poa_wm2 = _clear_sky_poa_at(
        ts_mid_utc,
        lat_deg,
        lon_deg,
        pv_tilt_deg,
        pv_azimuth_deg,
    )
    if clear_sky_poa_wm2 <= 0.0:
        return 0.0

    if primitives.is_finite_float(pv_peak_kwp) and pv_peak_kwp >= 0.0:
        effective_peak_kwp = float(pv_peak_kwp)
    else:
        effective_peak_kwp = float(solar_geometry.PV_PEAK_KWP)
    if effective_peak_kwp <= 0.0:
        return 0.0

    parsed_cloud_frac = primitives.parse_finite_float(cloud_cover_frac)
    if parsed_cloud_frac is None:
        clamped_cloud_frac = _DEFAULT_CLOUD_COVER_FRAC
    else:
        clamped_cloud_frac = max(0.0, min(1.0, parsed_cloud_frac))

    transmittance = 1.0 - 0.75 * math.pow(clamped_cloud_frac, 3.4)
    return max(0.0, effective_peak_kwp * clear_sky_poa_wm2 * transmittance)


def resolve_solar_series(
    slot_timestamps_utc: Sequence[int],
    cloud_cover_series: Sequence[float],
    solar_wh_by_ts: Mapping[Any, Any],
    solar_period_s: int,
    *,
    lat_deg: float,
    lon_deg: float,
    pv_peak_kwp: float,
    pv_tilt_deg: float,
    pv_azimuth_deg: float,
) -> tuple[list[float], list[SolarSource]]:
    """Scales `solar_wh_by_ts` via `solar_period_s` with cloud fallback."""
    effective_period_s = int(solar_period_s) if solar_period_s > 0 else 3600

    parsed_solar_entries: list[tuple[int, float]] = []
    for raw_ts, raw_energy_wh in solar_wh_by_ts.items():
        entry_ts_utc = time_utils.parse_ts_utc(raw_ts)
        parsed_energy_wh = primitives.parse_finite_float(raw_energy_wh)
        if entry_ts_utc is not None and parsed_energy_wh is not None:
            parsed_solar_entries.append((entry_ts_utc, max(0.0, parsed_energy_wh)))
    sorted_solar_entries = sorted(parsed_solar_entries)

    if sorted_solar_entries:
        min_solar_ts_utc: int | None = sorted_solar_entries[0][0]
        max_solar_ts_utc: int | None = sorted_solar_entries[-1][0] + effective_period_s
    else:
        min_solar_ts_utc = None
        max_solar_ts_utc = None

    quarter_power_by_ts: dict[int, float] = {}
    if effective_period_s < DT_PLAN_S:
        quarter_energy_wh: dict[int, float] = {}
        for entry_ts_utc, energy_wh in sorted_solar_entries:
            quarter_ts_utc = time_utils.align_to_quarter_utc(entry_ts_utc)
            quarter_energy_wh[quarter_ts_utc] = (
                quarter_energy_wh.get(quarter_ts_utc, 0.0) + energy_wh
            )
        quarter_power_by_ts = {
            quarter_ts_utc: 4.0 * total_wh
            for quarter_ts_utc, total_wh in quarter_energy_wh.items()
        }
    else:
        quarters_per_period = max(1, round(effective_period_s / DT_PLAN_S))
        for entry_ts_utc, energy_wh in sorted_solar_entries:
            period_start_utc = time_utils.align_to_quarter_utc(entry_ts_utc)
            if energy_wh <= 0.0:
                for quarter_index in range(quarters_per_period):
                    quarter_power_by_ts[
                        period_start_utc + quarter_index * DT_PLAN_S
                    ] = 0.0
            elif quarters_per_period == 1:
                quarter_power_by_ts[period_start_utc] = energy_wh * (
                    3600.0 / float(effective_period_s)
                )
            else:
                # Clear-sky POA disaggregation: weight multi-quarter (typically
                # hourly) Wh buckets by geometric clear-sky POA at each 15-min
                # midpoint so sunrise/sunset ramps stay realistic while exact
                # bucket energy is conserved (`sum(P_q * 0.25 h) == energy_wh`).
                clear_sky_weights = [
                    _clear_sky_poa_at(
                        time_utils.quarter_midpoint_utc(
                            period_start_utc + quarter_index * DT_PLAN_S
                        ),
                        lat_deg,
                        lon_deg,
                        pv_tilt_deg,
                        pv_azimuth_deg,
                    )
                    for quarter_index in range(quarters_per_period)
                ]
                weight_sum = sum(clear_sky_weights)
                power_scale = 4.0 * energy_wh / weight_sum if weight_sum > 0.0 else 0.0
                for quarter_index in range(quarters_per_period):
                    quarter_ts_utc = period_start_utc + quarter_index * DT_PLAN_S
                    quarter_power_by_ts[quarter_ts_utc] = (
                        clear_sky_weights[quarter_index] * power_scale
                    )

    pv_power_series_w: list[float] = []
    solar_source_series: list[SolarSource] = []
    for slot_index, slot_ts_utc in enumerate(slot_timestamps_utc):
        slot_mid_ts_utc = time_utils.quarter_midpoint_utc(slot_ts_utc)
        pv_power_w = quarter_power_by_ts.get(slot_ts_utc)
        if (
            pv_power_w is None
            and min_solar_ts_utc is not None
            and max_solar_ts_utc is not None
            and (min_solar_ts_utc - 43_200) <= slot_ts_utc <= (max_solar_ts_utc + 3600)
            and _clear_sky_poa_at(
                slot_mid_ts_utc,
                lat_deg,
                lon_deg,
                pv_tilt_deg,
                pv_azimuth_deg,
            )
            <= 0.0
        ):
            pv_power_w = 0.0

        if pv_power_w is not None:
            pv_power_series_w.append(max(0.0, pv_power_w))
            solar_source_series.append("forecast_solar")
        else:
            fallback_pv_w = kasten_czeplak_pv_fallback_w(
                slot_mid_ts_utc,
                cloud_cover_series[slot_index],
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                pv_peak_kwp=pv_peak_kwp,
                pv_tilt_deg=pv_tilt_deg,
                pv_azimuth_deg=pv_azimuth_deg,
            )
            pv_power_series_w.append(fallback_pv_w)
            solar_source_series.append("clear_sky_cloud_fallback")
    return pv_power_series_w, solar_source_series


def merge_solar_cache(
    existing: ForecastCacheSnapshot | None,
    new_solar_wh: Mapping[Any, Any] | None,
    solar_period_s: int | None,
    solar_fetched_utc: int | None,
    *,
    now_ts_utc: int,
    prune_before_utc: int,
) -> tuple[dict[int, float], int, int | None]:
    """Merges incoming solar Wh forecasts into the pruned timestamp-keyed cache."""
    if existing is not None:
        existing_solar_period_s = existing.solar_period_s
        resolved_solar_fetched_utc: int | None = existing.solar_fetched_utc
    else:
        existing_solar_period_s = 3600
        resolved_solar_fetched_utc = None

    effective_solar_period_s = (
        int(solar_period_s)
        if solar_period_s and solar_period_s > 0
        else existing_solar_period_s
    )

    incoming_solar_wh: dict[int, float] = {}
    for raw_ts, raw_energy_wh in (new_solar_wh or {}).items():
        solar_ts_utc = time_utils.parse_ts_utc(raw_ts)
        parsed_energy_wh = primitives.parse_finite_float(raw_energy_wh)
        if (
            solar_ts_utc is not None
            and solar_ts_utc >= prune_before_utc
            and parsed_energy_wh is not None
        ):
            incoming_solar_wh[solar_ts_utc] = max(0.0, parsed_energy_wh)

    merged_solar_wh: dict[int, float] = {}
    keep_existing_solar = existing is not None and (
        not incoming_solar_wh or effective_solar_period_s == existing_solar_period_s
    )
    if keep_existing_solar and existing is not None:
        for solar_ts_utc, energy_wh in existing.solar_wh_by_ts.items():
            if solar_ts_utc >= prune_before_utc and primitives.is_finite_float(
                energy_wh
            ):
                merged_solar_wh[int(solar_ts_utc)] = max(0.0, float(energy_wh))

    if incoming_solar_wh:
        merged_solar_wh.update(incoming_solar_wh)
        resolved_solar_fetched_utc = (
            solar_fetched_utc if solar_fetched_utc is not None else now_ts_utc
        )
    return merged_solar_wh, effective_solar_period_s, resolved_solar_fetched_utc
