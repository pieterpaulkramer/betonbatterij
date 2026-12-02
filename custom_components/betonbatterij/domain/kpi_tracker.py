"""Pure-Python KPI 1, KPI 2, and KPI 3 accumulator and snapshot builder.

Single owner of the three Layer-2a KPIs on typed `KpiState`: weighted bare EPEX
price (`cop_model.corrected_wp_electrical_power_w`), compressor starts with
reset guard, and 15-min active-hour comfort % with 7-day rolling history.
Pure Python (`"requirements": []`) with zero `homeassistant.*`, `numpy`,
`scipy`, `zoh_kalman`, `hydraulics`, or `domain/engine.py` imports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace

from custom_components.betonbatterij.domain import (
    contracts,
    cop_model,
    layer2_contracts,
    time_utils,
)

KPI_MIN_ENERGY_KWH: float = 0.05
KPI_MIN_DAY_AVG_CT: float = 1.0
KPI_MIN_COMFORT_QUARTERS: int = 4
KPI_MAX_OPS_STEP: int = 10
KPI_HISTORY_MAX_DAYS: int = 7
COMFORT_LOWER_TOL_C: float = 0.5
COMFORT_UPPER_TOL_C: float = 1.0

_NON_WK_ZONES: tuple[layer2_contracts.ZoneKey, ...] = tuple(
    zone_key
    for zone_key in layer2_contracts.CANONICAL_ZONE_KEYS
    if zone_key is not layer2_contracts.ZoneKey.WK
)


def compute_wp_electrical_power_w(
    cop_params: contracts.CopParameters,
    p_wp_raw_el_w: float,
    f_comp_hz: float,
    *,
    internal_heater_on: bool = False,
) -> float:
    """Computes bias- and heater-corrected WP electrical power [W] for KPI 1."""
    return cop_model.corrected_wp_electrical_power_w(
        cop_params,
        p_wp_raw_el_w,
        f_comp_hz,
        internal_heater_on=internal_heater_on,
    )


def _nonneg_finite(value: float | None) -> float:
    if value is not None and not isinstance(value, bool) and math.isfinite(value):
        return max(0.0, float(value))
    return 0.0


def _percentage(hits: int, total_samples: int) -> float | None:
    if total_samples <= 0:
        return None
    return 100.0 * hits / total_samples


def _savings_pct(
    day_avg_ct: float | None,
    weighted_ct: float | None,
) -> float | None:
    if day_avg_ct is None or weighted_ct is None or day_avg_ct <= KPI_MIN_DAY_AVG_CT:
        return None
    return 100.0 * (day_avg_ct - weighted_ct) / day_avg_ct


def _rollover_day_if_needed(
    kpi_state: layer2_contracts.KpiState,
    day_local: str,
) -> layer2_contracts.KpiState:
    current_day = kpi_state.today.day_local
    if current_day == day_local:
        return kpi_state
    if not current_day:
        return replace(
            kpi_state,
            today=replace(kpi_state.today, day_local=day_local),
        )
    if day_local < current_day:
        return kpi_state
    retained_history = tuple(
        day_record
        for day_record in kpi_state.history_7d
        if day_record.day_local != current_day
    )
    updated_history = (*retained_history, kpi_state.today)
    return layer2_contracts.KpiState(
        today=layer2_contracts.KpiDayRecord(day_local=day_local),
        history_7d=updated_history[-KPI_HISTORY_MAX_DAYS:],
        last_valid_epex_weighted_ct_kwh=(kpi_state.last_valid_epex_weighted_ct_kwh),
        last_ops_counter=kpi_state.last_ops_counter,
    )


def _update_comfort(
    today: layer2_contracts.KpiDayRecord,
    t_air_wk_c: float | None,
    t_set_wk_c: float | None,
    *,
    wk_active_hour: bool,
    active_zone_in_band: (tuple[bool, ...] | Mapping[layer2_contracts.ZoneKey, bool]),
) -> tuple[
    dict[layer2_contracts.ZoneKey, int],
    dict[layer2_contracts.ZoneKey, int],
    bool,
]:
    comfort_hits_by_zone = dict(today.comfort_hits_by_zone)
    comfort_totals_by_zone = dict(today.comfort_total_by_zone)
    recorded_any = False
    has_wk_mapping = (
        isinstance(active_zone_in_band, Mapping)
        and layer2_contracts.ZoneKey.WK in active_zone_in_band
    )
    if (
        not has_wk_mapping
        and wk_active_hour
        and t_air_wk_c is not None
        and t_set_wk_c is not None
        and math.isfinite(t_air_wk_c)
        and math.isfinite(t_set_wk_c)
    ):
        wk_key = layer2_contracts.ZoneKey.WK
        comfort_totals_by_zone[wk_key] = comfort_totals_by_zone.get(wk_key, 0) + 1
        lower_bound_c = t_set_wk_c - COMFORT_LOWER_TOL_C - 1e-9
        upper_bound_c = t_set_wk_c + COMFORT_UPPER_TOL_C + 1e-9
        if lower_bound_c <= t_air_wk_c <= upper_bound_c:
            comfort_hits_by_zone[wk_key] = comfort_hits_by_zone.get(wk_key, 0) + 1
        recorded_any = True

    zone_band_items: Iterable[tuple[layer2_contracts.ZoneKey, bool]]
    if isinstance(active_zone_in_band, Mapping):
        zone_band_items = active_zone_in_band.items()
    else:
        zone_band_items = (
            (_NON_WK_ZONES[index % len(_NON_WK_ZONES)], is_in_band)
            for index, is_in_band in enumerate(active_zone_in_band)
        )
    for zone_key, is_in_band in zone_band_items:
        comfort_totals_by_zone[zone_key] = comfort_totals_by_zone.get(zone_key, 0) + 1
        if is_in_band:
            comfort_hits_by_zone[zone_key] = comfort_hits_by_zone.get(zone_key, 0) + 1
        recorded_any = True
    return comfort_hits_by_zone, comfort_totals_by_zone, recorded_any


def update_kpi_state(
    state: layer2_contracts.KpiState,
    *,
    now_utc: int,
    dt_s: float,
    p_kaal_eur_kwh: float | None,
    wp_power_el_w: float,
    ac_power_el_w: float,
    sonoff_power_w: float,
    wp_ops_counter: int | None,
    t_air_wk_c: float | None = None,
    t_set_wk_c: float | None = None,
    wk_active_hour: bool = False,
    active_zone_in_band: (
        tuple[bool, ...] | Mapping[layer2_contracts.ZoneKey, bool]
    ) = (),
    is_heating_mode: bool = True,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> layer2_contracts.KpiState:
    """Updates immutable `KpiState` for one execution tick (KPI 1, 2, and 3)."""
    day_local = time_utils.utc_to_local_dt(now_utc, tz_name).date().isoformat()
    kpi_state = _rollover_day_if_needed(state, day_local)
    today = kpi_state.today
    current_quarter_utc = (
        int(now_utc) // layer2_contracts.DT_PLAN_S
    ) * layer2_contracts.DT_PLAN_S

    total_power_w = (
        _nonneg_finite(wp_power_el_w)
        + _nonneg_finite(ac_power_el_w)
        + _nonneg_finite(sonoff_power_w)
    )
    tick_energy_kwh = total_power_w * (_nonneg_finite(dt_s) / 3_600_000.0)

    weighted_cost_sum = today.epex_weighted_num
    energy_sum_kwh = today.epex_weighted_den
    price_sum_ct = today.epex_price_sum_ct
    price_sample_count = today.epex_price_count
    last_valid_weighted_ct = kpi_state.last_valid_epex_weighted_ct_kwh
    last_epex_quarter_utc = kpi_state.last_epex_quarter_utc

    if (
        p_kaal_eur_kwh is not None
        and not isinstance(p_kaal_eur_kwh, bool)
        and math.isfinite(p_kaal_eur_kwh)
    ):
        bare_price_ct_kwh = 100.0 * float(p_kaal_eur_kwh)
        weighted_cost_sum += tick_energy_kwh * bare_price_ct_kwh
        energy_sum_kwh += tick_energy_kwh
        if energy_sum_kwh >= KPI_MIN_ENERGY_KWH:
            last_valid_weighted_ct = weighted_cost_sum / energy_sum_kwh
        if last_epex_quarter_utc != current_quarter_utc:
            price_sum_ct += bare_price_ct_kwh
            price_sample_count += 1
            last_epex_quarter_utc = current_quarter_utc

    starts_today = today.starts_today
    last_ops_counter = kpi_state.last_ops_counter
    if isinstance(wp_ops_counter, int) and not isinstance(wp_ops_counter, bool):
        if last_ops_counter is not None:
            ops_delta = wp_ops_counter - last_ops_counter
            if 0 <= ops_delta <= KPI_MAX_OPS_STEP:
                starts_today += ops_delta
        last_ops_counter = wp_ops_counter

    comfort_hits_by_zone: Mapping[layer2_contracts.ZoneKey, int] = (
        today.comfort_hits_by_zone
    )
    comfort_totals_by_zone: Mapping[layer2_contracts.ZoneKey, int] = (
        today.comfort_total_by_zone
    )
    last_comfort_quarter_utc = kpi_state.last_comfort_quarter_utc
    if is_heating_mode and last_comfort_quarter_utc != current_quarter_utc:
        comfort_hits_by_zone, comfort_totals_by_zone, recorded_any = _update_comfort(
            today,
            t_air_wk_c,
            t_set_wk_c,
            wk_active_hour=wk_active_hour,
            active_zone_in_band=active_zone_in_band,
        )
        if recorded_any:
            last_comfort_quarter_utc = current_quarter_utc

    return layer2_contracts.KpiState(
        today=layer2_contracts.KpiDayRecord(
            day_local=today.day_local,
            epex_weighted_num=weighted_cost_sum,
            epex_weighted_den=energy_sum_kwh,
            epex_price_sum_ct=price_sum_ct,
            epex_price_count=price_sample_count,
            starts_today=starts_today,
            comfort_hits_by_zone=comfort_hits_by_zone,
            comfort_total_by_zone=comfort_totals_by_zone,
        ),
        history_7d=kpi_state.history_7d,
        last_valid_epex_weighted_ct_kwh=last_valid_weighted_ct,
        last_ops_counter=last_ops_counter,
        last_epex_quarter_utc=last_epex_quarter_utc,
        last_comfort_quarter_utc=last_comfort_quarter_utc,
    )


def build_kpi_snapshot(
    state: layer2_contracts.KpiState,
    *,
    is_heating_mode: bool = True,
) -> layer2_contracts.KpiSnapshot:
    """Builds immutable `KpiSnapshot` from typed `KpiState` (today + 7d)."""
    today = state.today
    if today.epex_price_count > 0:
        today_epex_avg_ct: float | None = (
            today.epex_price_sum_ct / today.epex_price_count
        )
    else:
        today_epex_avg_ct = None

    if today.epex_weighted_den >= KPI_MIN_ENERGY_KWH:
        today_epex_weighted_ct: float | None = (
            today.epex_weighted_num / today.epex_weighted_den
        )
    elif is_heating_mode:
        today_epex_weighted_ct = state.last_valid_epex_weighted_ct_kwh
    else:
        today_epex_weighted_ct = None

    if today_epex_avg_ct is not None and today_epex_weighted_ct is not None:
        today_epex_delta_ct: float | None = today_epex_avg_ct - today_epex_weighted_ct
    else:
        today_epex_delta_ct = None

    all_days = (*state.history_7d[-(KPI_HISTORY_MAX_DAYS - 1) :], today)
    energy_sum_7d_kwh = sum(day_record.epex_weighted_den for day_record in all_days)
    price_count_7d = sum(day_record.epex_price_count for day_record in all_days)
    if energy_sum_7d_kwh >= KPI_MIN_ENERGY_KWH:
        weighted_cost_7d = sum(day_record.epex_weighted_num for day_record in all_days)
        epex_weighted_7d_ct: float | None = weighted_cost_7d / energy_sum_7d_kwh
    else:
        epex_weighted_7d_ct = None

    if price_count_7d > 0:
        price_sum_7d = sum(day_record.epex_price_sum_ct for day_record in all_days)
        epex_avg_7d_ct: float | None = price_sum_7d / price_count_7d
    else:
        epex_avg_7d_ct = None

    starts_per_day = [
        day_record.starts_today for day_record in all_days if day_record.day_local
    ]
    if starts_per_day:
        starts_7d_avg: float | None = sum(starts_per_day) / float(len(starts_per_day))
    else:
        starts_7d_avg = None

    today_comfort_hits = sum(today.comfort_hits_by_zone.values())
    today_comfort_total = sum(today.comfort_total_by_zone.values())
    wk_comfort_hits = today.comfort_hits_by_zone.get(layer2_contracts.ZoneKey.WK, 0)
    wk_comfort_total = today.comfort_total_by_zone.get(layer2_contracts.ZoneKey.WK, 0)

    comfort_hits_7d = sum(
        sum(day_record.comfort_hits_by_zone.values()) for day_record in all_days
    )
    comfort_total_7d = sum(
        sum(day_record.comfort_total_by_zone.values()) for day_record in all_days
    )
    comfort_active_7d_pct = _percentage(comfort_hits_7d, comfort_total_7d)

    wk_hits_7d = sum(
        day_record.comfort_hits_by_zone.get(layer2_contracts.ZoneKey.WK, 0)
        for day_record in all_days
    )
    wk_total_7d = sum(
        day_record.comfort_total_by_zone.get(layer2_contracts.ZoneKey.WK, 0)
        for day_record in all_days
    )
    comfort_wk_7d_pct = _percentage(wk_hits_7d, wk_total_7d)

    if today_comfort_total >= KPI_MIN_COMFORT_QUARTERS:
        comfort_active_pct = _percentage(today_comfort_hits, today_comfort_total)
    else:
        comfort_active_pct = comfort_active_7d_pct

    if wk_comfort_total > 0:
        comfort_wk_pct = _percentage(wk_comfort_hits, wk_comfort_total)
    else:
        comfort_wk_pct = comfort_wk_7d_pct

    comfort_per_zone_pct: dict[layer2_contracts.ZoneKey, float] = {}
    for zone_key in layer2_contracts.CANONICAL_ZONE_KEYS:
        zone_total_samples = today.comfort_total_by_zone.get(zone_key, 0)
        if zone_total_samples > 0:
            zone_hits = today.comfort_hits_by_zone.get(zone_key, 0)
            comfort_per_zone_pct[zone_key] = round(
                100.0 * zone_hits / zone_total_samples, 1
            )

    return layer2_contracts.KpiSnapshot(
        day_local=today.day_local,
        epex_weighted_ct_kwh=today_epex_weighted_ct,
        epex_day_avg_ct_kwh=today_epex_avg_ct,
        epex_delta_ct_kwh=today_epex_delta_ct,
        epex_savings_pct=_savings_pct(today_epex_avg_ct, today_epex_weighted_ct),
        epex_weighted_7d_ct_kwh=epex_weighted_7d_ct,
        epex_day_avg_7d_ct_kwh=epex_avg_7d_ct,
        epex_savings_7d_pct=_savings_pct(epex_avg_7d_ct, epex_weighted_7d_ct),
        starts_today=today.starts_today,
        starts_7d_avg=starts_7d_avg,
        comfort_active_pct=comfort_active_pct,
        comfort_wk_pct=comfort_wk_pct,
        comfort_active_7d_pct=comfort_active_7d_pct,
        comfort_wk_7d_pct=comfort_wk_7d_pct,
        comfort_measured_quarters=today_comfort_total,
        comfort_per_zone_pct=comfort_per_zone_pct,
    )


__all__ = [
    "COMFORT_LOWER_TOL_C",
    "COMFORT_UPPER_TOL_C",
    "KPI_HISTORY_MAX_DAYS",
    "KPI_MAX_OPS_STEP",
    "KPI_MIN_COMFORT_QUARTERS",
    "KPI_MIN_DAY_AVG_CT",
    "KPI_MIN_ENERGY_KWH",
    "build_kpi_snapshot",
    "compute_wp_electrical_power_w",
    "update_kpi_state",
]
