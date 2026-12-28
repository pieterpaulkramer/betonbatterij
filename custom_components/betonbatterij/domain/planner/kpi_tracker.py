"""Pure-Python KPI 1, KPI 2, and KPI 3 accumulator and snapshot builder.

Single owner of the three control KPIs on typed `KpiState`: weighted bare EPEX
price, compressor starts with reset guard, and 15-min active-hour comfort %
with 7-day rolling history. Pure Python (`"requirements": []`) with zero
`homeassistant.*`, `numpy`, `scipy`, or `domain/twin/` imports.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import replace

from .. import primitives, time_utils
from ..control_contracts import (
    CANONICAL_ZONE_KEYS,
    DT_PLAN_S,
    ActiveTarget,
    KpiDayRecord,
    KpiSnapshot,
    KpiState,
    SetpointSource,
    ZoneDemand,
    ZoneKey,
    ZoneLiveState,
)

KPI_MIN_ENERGY_KWH: float = 0.05
KPI_MIN_DAY_AVG_CT: float = 1.0
KPI_MIN_COMFORT_QUARTERS: int = 4
KPI_MAX_OPS_STEP: int = 10
KPI_HISTORY_MAX_DAYS: int = 7
COMFORT_LOWER_TOL_C: float = 0.5
COMFORT_UPPER_TOL_C: float = 1.0
_ACTIVE_COMFORT_SOURCES: frozenset[SetpointSource] = frozenset(
    {
        SetpointSource.SCHEDULE_ACTIVE,
        SetpointSource.FIXED_COMFORT,
        SetpointSource.GUESTS,
        SetpointSource.OVERRIDE,
        SetpointSource.BOOST,
    }
)


def evaluate_active_comfort_band(
    zone_demands: Mapping[ZoneKey, ZoneDemand],
    live_zones: Mapping[ZoneKey, ZoneLiveState],
    *,
    open_window_zones: Collection[ZoneKey] = frozenset(),
) -> dict[ZoneKey, bool]:
    """Evaluate whether each actively scheduled zone is inside the comfort band."""
    in_band: dict[ZoneKey, bool] = {}
    for zone_key, zone_demand in zone_demands.items():
        if not (
            isinstance(zone_demand, ActiveTarget)
            and zone_demand.source in _ACTIVE_COMFORT_SOURCES
        ):
            continue
        if zone_key in open_window_zones:
            continue
        live_zone = live_zones.get(zone_key)
        if (
            live_zone is not None
            and not live_zone.sensor_stale
            and primitives.is_finite_float(live_zone.t_air_c)
        ):
            lo = zone_demand.t_set_c - COMFORT_LOWER_TOL_C - 1e-9
            hi = zone_demand.t_set_c + COMFORT_UPPER_TOL_C + 1e-9
            in_band[zone_key] = lo <= live_zone.t_air_c <= hi
    return in_band


def _nonneg_finite(value: float | None) -> float:
    return max(0.0, float(value)) if primitives.is_finite_float(value) else 0.0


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
    kpi_state: KpiState,
    day_local: str,
) -> KpiState:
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
    return KpiState(
        today=KpiDayRecord(day_local=day_local),
        history_7d=updated_history[-KPI_HISTORY_MAX_DAYS:],
        last_valid_epex_weighted_ct_kwh=(kpi_state.last_valid_epex_weighted_ct_kwh),
        last_ops_counter=kpi_state.last_ops_counter,
    )


def _update_comfort(
    today: KpiDayRecord,
    active_zone_in_band: Mapping[ZoneKey, bool],
) -> tuple[
    dict[ZoneKey, int],
    dict[ZoneKey, int],
    bool,
]:
    comfort_hits_by_zone = dict(today.comfort_hits_by_zone)
    comfort_totals_by_zone = dict(today.comfort_total_by_zone)
    recorded_any = False
    for zone_key, is_in_band in active_zone_in_band.items():
        comfort_totals_by_zone[zone_key] = comfort_totals_by_zone.get(zone_key, 0) + 1
        if is_in_band:
            comfort_hits_by_zone[zone_key] = comfort_hits_by_zone.get(zone_key, 0) + 1
        recorded_any = True
    return comfort_hits_by_zone, comfort_totals_by_zone, recorded_any


def update_kpi_state(  # noqa: PLR0913
    state: KpiState,
    *,
    now_utc: int,
    dt_s: float,
    p_kaal_eur_kwh: float | None,
    wp_power_el_w: float,
    ac_power_el_w: float,
    sonoff_power_w: float,
    wp_ops_counter: int | None,
    active_zone_in_band: Mapping[ZoneKey, bool] | None = None,
    is_heating_mode: bool = True,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> KpiState:
    """Updates immutable `KpiState` for one execution tick (KPI 1, 2, and 3)."""
    day_local = time_utils.utc_to_local_dt(now_utc, tz_name).date().isoformat()
    kpi_state = _rollover_day_if_needed(state, day_local)
    today = kpi_state.today
    current_quarter_utc = (int(now_utc) // DT_PLAN_S) * DT_PLAN_S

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

    if primitives.is_finite_float(p_kaal_eur_kwh):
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

    comfort_hits_by_zone: Mapping[ZoneKey, int] = today.comfort_hits_by_zone
    comfort_totals_by_zone: Mapping[ZoneKey, int] = today.comfort_total_by_zone
    last_comfort_quarter_utc = kpi_state.last_comfort_quarter_utc
    if is_heating_mode and last_comfort_quarter_utc != current_quarter_utc:
        comfort_hits_by_zone, comfort_totals_by_zone, recorded_any = _update_comfort(
            today,
            active_zone_in_band or {},
        )
        if recorded_any:
            last_comfort_quarter_utc = current_quarter_utc

    return KpiState(
        today=KpiDayRecord(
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
    state: KpiState,
    *,
    is_heating_mode: bool = True,
) -> KpiSnapshot:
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
    wk_comfort_hits = today.comfort_hits_by_zone.get(ZoneKey.WK, 0)
    wk_comfort_total = today.comfort_total_by_zone.get(ZoneKey.WK, 0)

    comfort_hits_7d = sum(
        sum(day_record.comfort_hits_by_zone.values()) for day_record in all_days
    )
    comfort_total_7d = sum(
        sum(day_record.comfort_total_by_zone.values()) for day_record in all_days
    )
    comfort_active_7d_pct = _percentage(comfort_hits_7d, comfort_total_7d)

    wk_hits_7d = sum(
        day_record.comfort_hits_by_zone.get(ZoneKey.WK, 0) for day_record in all_days
    )
    wk_total_7d = sum(
        day_record.comfort_total_by_zone.get(ZoneKey.WK, 0) for day_record in all_days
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

    comfort_per_zone_pct: dict[ZoneKey, float] = {}
    for zone_key in CANONICAL_ZONE_KEYS:
        zone_total_samples = today.comfort_total_by_zone.get(zone_key, 0)
        if zone_total_samples > 0:
            zone_hits = today.comfort_hits_by_zone.get(zone_key, 0)
            comfort_per_zone_pct[zone_key] = round(
                100.0 * zone_hits / zone_total_samples, 1
            )

    return KpiSnapshot(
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
