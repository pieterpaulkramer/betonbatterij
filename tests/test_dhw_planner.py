"""Unit and regression tests for `domain/sonoff_guard.py` & `domain/dhw_planner.py`.

Covers the 1-minute Sonoff 2.8 kW safety guard (P0-3 2-phase mutex, P0-4 62 °C
session-latch, 150 m watchdog + 12 h auto-recovery C2, sensor fail-safe, M4
rising-edge streaks) and Strategy-A DHW/legionella planner (Decisions 1 & 3,
P0-5 8 K force pulse, P0-11 offline HeishaMon backup, rolling 12..28 h window,
Choice-I COP-monotone scoring, 1-pass vs <=2 overlap CV coupling, and 2-stage
vacation return). Runs 100% offline in pure Python (`"requirements": []`).
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, get_args

import pytest

from custom_components.betonbatterij.domain import (
    contracts,
    cop_model,
    planner_objective,
    priors,
)
from custom_components.betonbatterij.domain import dhw_planner as dp
from custom_components.betonbatterij.domain import layer2_contracts as l2
from custom_components.betonbatterij.domain import sonoff_guard as sg

_CET = timezone(timedelta(hours=1))
_RC = l2.ReasonCode
_MODE = l2.SystemMode


def _cet_ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    """Builds a UTC epoch timestamp [s] from a CET (`UTC+1`) wall time."""
    return int(
        datetime(year, month, day, hour, minute, tzinfo=_CET)
        .astimezone(UTC)
        .timestamp()
    )


def _mode_snap(
    mode: l2.SystemMode = _MODE.SLIM,
    *,
    fallback_basis: bool = False,
    cooling_active: bool = False,
) -> l2.EffectiveModeSnapshot:
    return l2.EffectiveModeSnapshot(
        configured_mode=mode,
        effective_mode=mode,
        fallback_basis=fallback_basis,
        cooling_active=cooling_active,
        manual_summer_lock=(mode is _MODE.ZOMER),
        reason=_RC.SUMMER if mode is _MODE.ZOMER else _RC.EPEX_CHARGING,
    )


class _StubTwin:
    """Minimal pure-Python `ThermalTwinProtocol` stub backed by `cop_model`."""

    def __init__(
        self,
        cop_params: contracts.CopParameters = priors.DAY1_COP_PARAMS,
        *,
        fixed_cop_dhw: float | None = None,
    ) -> None:
        self._cop_params = cop_params
        self._fixed_cop_dhw = fixed_cop_dhw

    @property
    def cop_params(self) -> contracts.CopParameters:
        return self._cop_params

    @property
    def buffer_offsets(self) -> contracts.BufferSensorOffsets:
        return priors.DAY1_BUFFER_OFFSETS

    @property
    def param_epoch(self) -> int:
        return 1

    @property
    def latitude_deg(self) -> float:
        return priors.LATITUDE_DEG

    @property
    def longitude_deg(self) -> float:
        return priors.LONGITUDE_DEG

    @property
    def pv_peak_kwp(self) -> float:
        return priors.PV_PEAK_KWP

    @property
    def pv_tilt_deg(self) -> float:
        return priors.PV_TILT_DEG

    @property
    def pv_azimuth_deg(self) -> float:
        return priors.PV_AZIMUTH_DEG

    def get_interfloor_cache(self) -> Mapping[str, tuple[float, int]]:
        return {}

    def predict_cop_dhw(
        self,
        t_out_c: float,
        t_dhw_start_c: float,
        t_dhw_target_c: float,
        rh_out_pct: float = 80.0,
    ) -> float:
        if self._fixed_cop_dhw is not None:
            return self._fixed_cop_dhw
        return cop_model.predict_cop_dhw(
            self._cop_params,
            t_out_c=t_out_c,
            t_dhw_start_c=t_dhw_start_c,
            t_dhw_target_c=t_dhw_target_c,
            rh_out_pct=rh_out_pct,
        )

    def predict_cop_cv(
        self, t_out_c: float, t_sup_c: float, rh_out_pct: float = 80.0
    ) -> float:
        return cop_model.predict_cop_cv(self._cop_params, t_out_c, t_sup_c, rh_out_pct)

    def predict_cop_cv_grid(
        self,
        t_out_c: float,
        rh_out_pct: float,
        t_sup_values: Sequence[float],
    ) -> tuple[float, ...]:
        return cop_model.predict_cop_cv_grid(
            t_out_c, rh_out_pct, t_sup_values, self._cop_params
        )

    def get_zone_snapshot(self, zone: contracts.ZoneId) -> Any:
        raise NotImplementedError

    def simulate_step(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def simulate_horizon(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def compile_horizon_stepper(
        self,
        zone: contracts.ZoneId,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        dt_s: float = 900.0,
    ) -> contracts.CompiledHorizonStepper:
        raise NotImplementedError

    def estimate_coast_duration(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def estimate_preheat_lead_time(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def tcap_min_thermal_power_w(self, t_out_c: float, t_sup_c: float) -> float:
        return 3000.0

    def estimate_total_sink_capacity_w(self, *args: Any, **kwargs: Any) -> float:
        return 3500.0

    def get_unmodeled_floor_proxies(self) -> dict[str, float]:
        return {}

    def get_flow_rates_l_min(self) -> dict[str, float]:
        return {}

    def effective_k_hx_by_group_w_k(self) -> Mapping[str, float]:
        return {}

    def zone_flow_l_min(self, zone_key: str) -> float:
        return 0.0

    def capture_planning_snapshot(self) -> Any:
        return self

    def export_solver_model(self, zone: contracts.ZoneId, dt_s: float = 1800.0) -> Any:
        raise NotImplementedError


def _make_horizon(
    t0_utc: int,
    n_slots: int,
    prices: Sequence[float] | None = None,
    t_outs: Sequence[float] | None = None,
    rhs: Sequence[float] | None = None,
    *,
    default_price: float = 0.20,
    default_t_out: float = 7.0,
    default_rh: float = 75.0,
    fallback_basis_required: bool = False,
) -> l2.HorizonForecast:
    """Builds a deterministic aligned 15-minute `HorizonForecast`."""
    slots = tuple(
        l2.ForecastSlot(
            ts_utc=t0_utc + k * l2.DT_PLAN_S,
            p_kaal_eur_kwh=(float(prices[k]) if prices is not None else default_price),
            t_out_c=float(t_outs[k]) if t_outs is not None else default_t_out,
            v_wind_ms=3.0,
            rh_out_pct=float(rhs[k]) if rhs is not None else default_rh,
            rh_source="forecast",
            p_pv_forecast_w=0.0,
            solar_source="clear_sky_cloud_fallback",
            cloud_cover_frac=0.5,
        )
        for k in range(n_slots)
    )
    return l2.HorizonForecast(
        t0_utc=t0_utc,
        slots=slots,
        quality=(
            l2.ForecastQuality.FALLBACK_BASIS
            if fallback_basis_required or n_slots == 0
            else l2.ForecastQuality.FULL
        ),
        fallback_basis_required=fallback_basis_required,
        epex_resolution="quarter",
        covers_tomorrow=n_slots >= 96,
    )


def _dhw_live(
    *,
    t_top: float | None = 44.0,
    t_bot: float | None = 36.5,
    t_ntc: float | None = 41.0,
    top_fresh: bool = True,
    ntc_fresh: bool = True,
    valve: Any = "Room",
    target_c: float | None = 52.0,
    sonoff_on: bool = False,
    wp_heater_on: bool = False,
) -> l2.DhwLiveState:
    return l2.DhwLiveState(
        t_top_c=t_top,
        t_bot_c=t_bot,
        t_ntc_c=t_ntc,
        top_fresh=top_fresh,
        ntc_fresh=ntc_fresh,
        threeway_valve=valve,
        heishamon_dhw_target_c=target_c,
        sonoff_heater_on=sonoff_on,
        wp_internal_heater_on=wp_heater_on,
    )


class _MockCvEvaluator:
    """Deterministic `evaluate_cv(dhw_reserved_slots) -> DayPlan` callable."""

    def __init__(
        self,
        forecast: l2.HorizonForecast,
        *,
        preferred_block: tuple[int, int],
        base_cv_cost_ct: float = 40.0,
        overlap_penalty_ct: float = 15.0,
        mode: l2.EffectiveModeSnapshot | None = None,
    ) -> None:
        self._forecast = forecast
        self._start, self._end = preferred_block
        self._preferred = frozenset(range(self._start, self._end))
        self._base_ct = base_cv_cost_ct
        self._penalty_ct = overlap_penalty_ct
        self._mode = mode or _mode_snap()
        self.calls: list[frozenset[int]] = []

    def __call__(self, reserved: frozenset[int]) -> l2.DayPlan:
        self.calls.append(reserved)
        overlaps = not self._preferred.isdisjoint(reserved)
        active = self._preferred - reserved
        total_ct = self._base_ct + (self._penalty_ct if overlaps else 0.0)
        blocks = (
            (l2.HeatingBlock(self._start, self._end, 28),)
            if not overlaps and self._end > self._start
            else ()
        )
        slots = tuple(
            l2.PlanSlot(
                ts_utc=sl.ts_utc,
                wp_active=(idx in active),
                t_sup_c=28 if idx in active else None,
                buffer_harvest_active=False,
                dhw_reserved=(idx in reserved),
                p_kaal_eur_kwh=sl.p_kaal_eur_kwh,
                predicted_cop_cv=4.0,
                predicted_t_air_c=19.5,
                predicted_t_floor_c=23.0,
                predicted_t_surface_c=22.0,
                predicted_t_buf_c=27.0,
                q_fh_wk_w=1500.0 if idx in active else 0.0,
                e_th_wp_kwh=0.8 if idx in active else 0.0,
                e_el_total_kwh=0.2 if idx in active else 0.0,
                slot_cost_ct=0.0,
            )
            for idx, sl in enumerate(self._forecast.slots)
        )
        return l2.DayPlan(
            created_ts_utc=self._forecast.t0_utc,
            mode=self._mode,
            param_epoch=1,
            hysteresis_kept_previous=False,
            candidates_evaluated=1,
            compute_time_ms=0.2,
            objective=l2.ObjectiveBreakdown(
                total_ct=total_ct,
                energy_ct=total_ct,
                cold_ct=0.0,
                warm_ct=0.0,
                switch_ct=0.0,
                terminal_value_ct=0.0,
                lambda_term_ct_kwh_th=4.0,
            ),
            blocks=blocks,
            slots=slots,
        )


# ============================================================================
# 1. sonoff_guard — P0-3, P0-4, Watchdog + 12h C2, Sensor Fail-Safe, M4 Streaks
# ============================================================================


def test_sonoff_guard_p0_3_two_phase_mutex() -> None:
    """Fix P0-3: Phase-1 defers DHW (ext & BB); Phase-2 cuts Sonoff on Tank/heater."""
    assert sg.DHW_SENSOR_FRESH_MAX_AGE_S == 600
    params = inspect.signature(sg.step_sonoff_guard).parameters
    assert "sonoff_power_w" in params
    assert "update_passive_dhw_streaks" in sg.__all__

    t0 = _cet_ts(2026, 1, 12, 13, 0)
    rt = l2.DhwRuntimeState()

    # Phase 1a: External Sonoff ON -> no OFF cmd, defers planned WP DHW!
    ext = sg.step_sonoff_guard(
        rt,
        legionella_requested=False,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=54.0,
        t_dhw_ntc_c=52.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0,
    )
    assert ext.sonoff_cmd is None
    assert ext.owned_by_bb is False
    assert ext.defer_planned_dhw is True
    assert ext.reason is _RC.LEGIONELLA_ACTIVE

    # Phase 1b: BB-owned Sonoff requested -> turns ON and defers planned WP DHW!
    bb = sg.step_sonoff_guard(
        rt,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=52.0,
        t_dhw_ntc_c=50.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0,
    )
    assert bb.sonoff_cmd is True
    assert bb.desired_sonoff_on is True
    assert bb.owned_by_bb is True
    assert bb.defer_planned_dhw is True
    assert bb.sonoff_started_utc == t0

    # Phase 2: Unconditional OFF on Tank OR wp_internal_heater_on (even external!).
    for valve, heater in (("Tank", False), ("Room", True)):
        cut = sg.step_sonoff_guard(
            bb.dhw_runtime,
            legionella_requested=True,
            wp_threeway_valve=valve,
            wp_internal_heater_on=heater,
            wp_cooling_active=False,
            t_dhw_top_c=54.0,
            t_dhw_ntc_c=52.0,
            top_fresh=True,
            ntc_fresh=True,
            live_sonoff_on=True,
            owned_by_bb=False,
            sonoff_started_utc=t0,
            dhw_target_c=52.0,
            cutoff_c=62.0,
            now_utc=t0 + 60,
        )
        assert cut.sonoff_cmd is False
        assert cut.desired_sonoff_on is False
        assert cut.owned_by_bb is False
        assert cut.sonoff_started_utc is None
        assert cut.reason is _RC.SAFE_HOLD


def test_sonoff_guard_p1_1_daily_tank_and_stale_idle_silence() -> None:
    """Fix P1-1: Idle unowned Sonoff emits zero spurious `turn_off` / `SAFE_HOLD`."""
    t0 = _cet_ts(2026, 1, 12, 13, 0)
    rt = l2.DhwRuntimeState()

    # Daily DHW Tank run (or wp_internal_heater_on) with Sonoff OFF & unowned -> silent.
    for valve, heater in (("Tank", False), ("Room", True)):
        r_idle = sg.step_sonoff_guard(
            rt,
            legionella_requested=False,
            wp_threeway_valve=valve,
            wp_internal_heater_on=heater,
            wp_cooling_active=False,
            t_dhw_top_c=48.0,
            t_dhw_ntc_c=46.0,
            top_fresh=True,
            ntc_fresh=True,
            live_sonoff_on=False,
            owned_by_bb=False,
            sonoff_started_utc=None,
            dhw_target_c=52.0,
            cutoff_c=62.0,
            now_utc=t0,
        )
        assert r_idle.sonoff_cmd is None
        assert r_idle.desired_sonoff_on is False
        assert r_idle.owned_by_bb is False
        assert r_idle.reason is None

    # Stale DHW sensors (`t_ref is None`) when idle & unowned -> silent (`None`).
    r_stale_idle = sg.step_sonoff_guard(
        rt,
        legionella_requested=False,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=None,
        t_dhw_ntc_c=None,
        top_fresh=False,
        ntc_fresh=False,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0,
    )
    assert r_stale_idle.sonoff_cmd is None
    assert r_stale_idle.desired_sonoff_on is False
    assert r_stale_idle.reason is None

    # When legionella IS requested while stale & idle -> no spurious OFF, SENSOR_STALE.
    r_stale_req = sg.step_sonoff_guard(
        rt,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=None,
        t_dhw_ntc_c=None,
        top_fresh=False,
        ntc_fresh=False,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0,
    )
    assert r_stale_req.sonoff_cmd is None
    assert r_stale_req.desired_sonoff_on is False
    assert r_stale_req.reason is _RC.SENSOR_STALE


def test_sonoff_guard_live_power_defect_watchdog() -> None:
    """Restored `< 100 W` after 5 min grace trips live BB run; safe in grace/ext."""
    assert pytest.approx(100.0) == sg.LEGIONELLA_POWER_MIN_W
    assert sg.LEGIONELLA_POWER_GRACE_S == 300

    t0 = _cet_ts(2026, 1, 12, 13, 0)
    rt_grace = l2.DhwRuntimeState(
        sonoff_started_utc=t0,
        sonoff_run_elapsed_s=239,
        legionella_owned_by_bb=True,
    )
    rt_bb = l2.DhwRuntimeState(
        sonoff_started_utc=t0,
        sonoff_run_elapsed_s=240,
        legionella_owned_by_bb=True,
    )

    # 1. During < 300 s startup grace (239 + 60 = 299 s): low power (0 W) must NOT trip.
    r_grace = sg.step_sonoff_guard(
        rt_grace,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=54.0,
        t_dhw_ntc_c=52.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 299,
        sonoff_power_w=0.0,
    )
    assert r_grace.dhw_runtime.legionella_watchdog_fault is False
    assert r_grace.dhw_runtime.sonoff_run_elapsed_s == 299
    assert r_grace.desired_sonoff_on is True
    assert r_grace.reason is _RC.LEGIONELLA_ACTIVE

    # 2. At >= 300 s (240 + 60 = 300 s) with < 100 W on live BB run -> fault!
    t_fault = t0 + sg.LEGIONELLA_POWER_GRACE_S
    r_fault = sg.step_sonoff_guard(
        rt_bb,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=54.0,
        t_dhw_ntc_c=52.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t_fault,
        sonoff_power_w=12.5,
    )
    assert r_fault.sonoff_cmd is False
    assert r_fault.desired_sonoff_on is False
    assert r_fault.owned_by_bb is False
    assert r_fault.dhw_runtime.legionella_watchdog_fault is True
    assert (
        r_fault.dhw_runtime.legionella_lockout_until_utc
        == t_fault + sg.LEGIONELLA_LOCKOUT_S
    )
    assert r_fault.reason is _RC.LEGIONELLA_FAULT

    # 3. Normal draw (>= 100 W) at >= 300 s -> stays active, no fault.
    r_ok = sg.step_sonoff_guard(
        rt_bb,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=54.0,
        t_dhw_ntc_c=52.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t_fault + 60,
        sonoff_power_w=2750.0,
    )
    assert r_ok.dhw_runtime.legionella_watchdog_fault is False
    assert r_ok.desired_sonoff_on is True

    # 4. Unavailable / NaN power meter -> never false-trips.
    for bad_p in (None, float("nan")):
        r_na = sg.step_sonoff_guard(
            rt_bb,
            legionella_requested=True,
            wp_threeway_valve="Room",
            wp_internal_heater_on=False,
            wp_cooling_active=False,
            t_dhw_top_c=54.0,
            t_dhw_ntc_c=52.0,
            top_fresh=True,
            ntc_fresh=True,
            live_sonoff_on=True,
            owned_by_bb=True,
            sonoff_started_utc=t0,
            dhw_target_c=52.0,
            cutoff_c=62.0,
            now_utc=t_fault + 60,
            sonoff_power_w=bad_p,
        )
        assert r_na.dhw_runtime.legionella_watchdog_fault is False
        assert r_na.desired_sonoff_on is True

    # 5. External run (`owned_by_bb=False`) with 0 W -> never trips.
    r_ext = sg.step_sonoff_guard(
        l2.DhwRuntimeState(),
        legionella_requested=False,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=54.0,
        t_dhw_ntc_c=52.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=False,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t_fault + 60,
        sonoff_power_w=0.0,
    )
    assert r_ext.dhw_runtime.legionella_watchdog_fault is False
    assert r_ext.sonoff_cmd is None


def test_sonoff_guard_p0_4_62c_session_latch_anti_chatter_and_monotonic_elapsed() -> (
    None
):
    """Fix P0-4 + P1-1: 62 °C latches session, keeps monotonic elapsed across dips."""
    t0 = _cet_ts(2026, 1, 12, 14, 0)
    rt = l2.DhwRuntimeState(
        sonoff_started_utc=t0 - 1800,
        sonoff_run_elapsed_s=1800,
        legionella_owned_by_bb=True,
    )

    # Hits 62.0 °C -> OFF, session latched, monotonic elapsed & started_utc kept!
    r_hit = sg.step_sonoff_guard(
        rt,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=62.0,
        t_dhw_ntc_c=60.5,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0 - 1800,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0,
    )
    assert r_hit.sonoff_cmd is False
    assert r_hit.desired_sonoff_on is False
    assert r_hit.sonoff_started_utc == t0 - 1800
    assert r_hit.dhw_runtime.sonoff_run_elapsed_s == 1860
    assert r_hit.dhw_runtime.legionella_session_latched is True
    assert r_hit.reason is _RC.ON_TARGET

    # Drops to 61.9 °C (>= 60.0 °C = 62 - 2 K) -> stays OFF (no chatter!), elapsed kept.
    r_619 = sg.step_sonoff_guard(
        r_hit.dhw_runtime,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=61.9,
        t_dhw_ntc_c=60.5,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=r_hit.sonoff_started_utc,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 60,
    )
    assert r_619.sonoff_cmd is None
    assert r_619.desired_sonoff_on is False
    assert r_619.dhw_runtime.legionella_session_latched is True
    assert r_619.dhw_runtime.sonoff_run_elapsed_s == 1860

    # Drops below 60.0 °C (59.9 °C) -> latch resets, resumes heating, keeps elapsed!
    r_599 = sg.step_sonoff_guard(
        r_619.dhw_runtime,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=59.9,
        t_dhw_ntc_c=58.5,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=r_619.sonoff_started_utc,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 120,
    )
    assert r_599.dhw_runtime.legionella_session_latched is False
    assert r_599.sonoff_cmd is True
    assert r_599.sonoff_started_utc == t0 - 1800
    assert r_599.dhw_runtime.sonoff_run_elapsed_s == 1860

    # Monotonic 9000 s watchdog still trips across 62 °C latch + < 60 °C dip even if
    # wall-clock `now_utc` jumps backward by 1 hour (NTP step)!
    rt_near = l2.DhwRuntimeState(
        sonoff_started_utc=t0,
        sonoff_run_elapsed_s=sg.LEGIONELLA_MAX_RUN_S - 180,  # 8820 s
        legionella_owned_by_bb=True,
    )
    # Step A: hits 62 °C -> 8880 s, latched OFF.
    r_a = sg.step_sonoff_guard(
        rt_near,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=62.1,
        t_dhw_ntc_c=60.5,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 60,
    )
    assert r_a.dhw_runtime.sonoff_run_elapsed_s == 8880
    # Step B: dips < 60 °C -> resumes ON with elapsed still 8880 s.
    r_b = sg.step_sonoff_guard(
        r_a.dhw_runtime,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=59.5,
        t_dhw_ntc_c=58.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=r_a.sonoff_started_utc,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 - 3600,  # Backward NTP clock jump!
    )
    assert r_b.sonoff_cmd is True
    assert r_b.dhw_runtime.sonoff_run_elapsed_s == 8880
    # Step C (+60 s active -> 8940 s, still backward NTP clock) -> still running.
    r_c = sg.step_sonoff_guard(
        r_b.dhw_runtime,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=59.8,
        t_dhw_ntc_c=58.5,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=r_b.sonoff_started_utc,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 - 3540,
        sonoff_power_w=2750.0,
    )
    assert r_c.dhw_runtime.sonoff_run_elapsed_s == 8940
    assert r_c.dhw_runtime.legionella_watchdog_fault is False
    # Step D (+60 s active -> 9000 s, still backward NTP clock) -> LEGIONELLA_FAULT!
    r_d = sg.step_sonoff_guard(
        r_c.dhw_runtime,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=59.8,
        t_dhw_ntc_c=58.5,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=r_c.sonoff_started_utc,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 - 3480,
        sonoff_power_w=2750.0,
    )
    assert r_d.sonoff_cmd is False
    assert r_d.dhw_runtime.legionella_watchdog_fault is True
    assert r_d.reason is _RC.LEGIONELLA_FAULT

    # Forward NTP jump (+20000 s) with 0 s accumulated must NOT false-trip watchdog!
    r_fwd = sg.step_sonoff_guard(
        l2.DhwRuntimeState(
            sonoff_started_utc=t0, sonoff_run_elapsed_s=0, legionella_owned_by_bb=True
        ),
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=55.0,
        t_dhw_ntc_c=54.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 20_000,
        sonoff_power_w=2750.0,
    )
    assert r_fwd.dhw_runtime.sonoff_run_elapsed_s == 60
    assert r_fwd.dhw_runtime.legionella_watchdog_fault is False
    assert r_fwd.desired_sonoff_on is True

    # End of request (`legionella_requested=False`) resets latch AND monotonic elapsed!
    r_end = sg.step_sonoff_guard(
        r_hit.dhw_runtime,
        legionella_requested=False,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=61.5,
        t_dhw_ntc_c=60.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 180,
    )
    assert r_end.dhw_runtime.legionella_session_latched is False
    assert r_end.dhw_runtime.sonoff_run_elapsed_s == 0
    assert r_end.sonoff_started_utc is None


def test_sonoff_guard_watchdog_150m_lockout_12h_recovery_c2_and_sensor_loss() -> None:
    """Tests 150 m watchdog, 12 h lockout, auto-recovery C2, and sensor fail-safe."""
    t0 = _cet_ts(2026, 1, 12, 12, 0)
    rt = l2.DhwRuntimeState(
        sonoff_started_utc=t0,
        sonoff_run_elapsed_s=sg.LEGIONELLA_MAX_RUN_S - 60,
        legionella_owned_by_bb=True,
    )

    # Sensor loss -> unconditional OFF & SENSOR_STALE.
    r_stale = sg.step_sonoff_guard(
        rt,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=55.0,
        t_dhw_ntc_c=54.0,
        top_fresh=False,
        ntc_fresh=False,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 600,
    )
    assert r_stale.sonoff_cmd is False
    assert r_stale.reason is _RC.SENSOR_STALE

    # Watchdog trips at 9000 s (150 min) -> 12 h (43200 s) lockout.
    t_wd = t0 + sg.LEGIONELLA_MAX_RUN_S
    r_wd = sg.step_sonoff_guard(
        rt,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=58.0,
        t_dhw_ntc_c=56.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t_wd,
    )
    assert r_wd.sonoff_cmd is False
    assert r_wd.dhw_runtime.legionella_watchdog_fault is True
    assert (
        r_wd.dhw_runtime.legionella_lockout_until_utc == t_wd + sg.LEGIONELLA_LOCKOUT_S
    )
    assert r_wd.reason is _RC.LEGIONELLA_FAULT

    # Still locked out at +43140 s; auto-recovers cleanly at +43200 s (C2)!
    r_locked = sg.step_sonoff_guard(
        r_wd.dhw_runtime,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=55.0,
        t_dhw_ntc_c=53.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t_wd + sg.LEGIONELLA_LOCKOUT_S - 60,
    )
    assert r_locked.dhw_runtime.legionella_watchdog_fault is True
    assert r_locked.desired_sonoff_on is False

    r_rec = sg.step_sonoff_guard(
        r_locked.dhw_runtime,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=55.0,
        t_dhw_ntc_c=53.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t_wd + sg.LEGIONELLA_LOCKOUT_S,
    )
    assert r_rec.dhw_runtime.legionella_watchdog_fault is False
    assert r_rec.dhw_runtime.legionella_lockout_until_utc is None
    assert r_rec.sonoff_cmd is True


def test_sonoff_guard_m4_edge_triggered_60c_and_hot_hold_streaks() -> None:
    """Fix M4: Rising-edge stamps for >=60 °C (15 m) & >=target-1 °C (5 m)."""
    t0 = _cet_ts(2026, 1, 12, 15, 0)
    rt = l2.DhwRuntimeState()

    # 16 ticks at 60.5 °C: hot-hold stamps on tick 5 (300 s), 60 °C stamps on
    # tick 15 (900 s), and NEITHER re-stamps on tick 16!
    for i in range(1, 17):
        res = sg.step_sonoff_guard(
            rt,
            legionella_requested=False,
            wp_threeway_valve="Room",
            wp_internal_heater_on=False,
            wp_cooling_active=False,
            t_dhw_top_c=60.5,
            t_dhw_ntc_c=59.0,
            top_fresh=True,
            ntc_fresh=True,
            live_sonoff_on=False,
            owned_by_bb=False,
            sonoff_started_utc=None,
            dhw_target_c=52.0,
            cutoff_c=62.0,
            now_utc=t0 + i * 60,
        )
        rt = res.dhw_runtime
        if i == 5:
            assert rt.last_dhw_completed_utc == t0 + 300
        if i == 15:
            assert rt.last_legionella_60c_utc == t0 + 900
    assert rt.last_dhw_completed_utc == t0 + 300
    assert rt.last_legionella_60c_utc == t0 + 900

    # Deadband [59.5, 60.0) preserves 60 °C streak; < 59.5 °C resets it.
    res_db = sg.step_sonoff_guard(
        rt,
        legionella_requested=False,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=59.7,
        t_dhw_ntc_c=58.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 17 * 60,
    )
    assert res_db.dhw_runtime.legionella_above_60c_s == 960
    res_rst = sg.step_sonoff_guard(
        res_db.dhw_runtime,
        legionella_requested=False,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=59.4,
        t_dhw_ntc_c=58.0,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=False,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0 + 18 * 60,
    )
    assert res_rst.dhw_runtime.legionella_above_60c_s == 0


def test_sonoff_guard_update_passive_dhw_streaks() -> None:
    """Verifies read-only passive streaks & preservation of all 7 active fields."""
    t0 = _cet_ts(2026, 1, 12, 16, 0)
    seed_rt = l2.DhwRuntimeState(
        saved_dhw_target_c=52.0,
        sonoff_started_utc=t0 - 1200,
        sonoff_run_elapsed_s=600,
        legionella_owned_by_bb=True,
        legionella_session_latched=True,
        legionella_watchdog_fault=True,
        legionella_lockout_until_utc=t0 + 1800,
    )

    def _assert_active_fields_untouched(rt: l2.DhwRuntimeState) -> None:
        assert rt.saved_dhw_target_c == seed_rt.saved_dhw_target_c
        assert rt.sonoff_started_utc == seed_rt.sonoff_started_utc
        assert rt.sonoff_run_elapsed_s == seed_rt.sonoff_run_elapsed_s
        assert rt.legionella_owned_by_bb is seed_rt.legionella_owned_by_bb
        assert rt.legionella_session_latched is seed_rt.legionella_session_latched
        assert rt.legionella_watchdog_fault is seed_rt.legionella_watchdog_fault
        assert rt.legionella_lockout_until_utc == seed_rt.legionella_lockout_until_utc

    # 1. Hot-hold streak (>= target - 1 °C for >= 300 s) stamps on rising edge.
    rt = seed_rt
    for i in range(1, 7):
        rt = sg.update_passive_dhw_streaks(
            rt,
            wp_threeway_valve="Room",
            t_dhw_top_c=51.5,
            t_dhw_ntc_c=50.0,
            top_fresh=True,
            ntc_fresh=True,
            dhw_target_c=52.0,
            now_utc=t0 + i * 60,
            dt_s=60.0,
        )
        _assert_active_fields_untouched(rt)
        if i < 5:
            assert rt.last_dhw_completed_utc is None
        else:
            assert rt.last_dhw_completed_utc == t0 + 300
    assert rt.dhw_hot_streak_s == 360

    # 2. 60 °C legionella streak (>= 900 s) stamps on tick 15, holds in [59.5, 60),
    #    resets below 59.5 °C, and keeps all 7 active fields intact even past lockout.
    t_leg0 = t0 + 2000  # Strictly past seed_rt.legionella_lockout_until_utc!
    for i in range(1, 17):
        rt = sg.update_passive_dhw_streaks(
            rt,
            wp_threeway_valve="Room",
            t_dhw_top_c=None,
            t_dhw_ntc_c=60.4,  # Also exercises NTC fallback when top is stale
            top_fresh=False,
            ntc_fresh=True,
            dhw_target_c=52.0,
            now_utc=t_leg0 + i * 60,
            dt_s=60.0,
        )
        _assert_active_fields_untouched(rt)
        if i < 15:
            assert rt.last_legionella_60c_utc is None
        else:
            assert rt.last_legionella_60c_utc == t_leg0 + 900
    assert rt.legionella_above_60c_s == 960

    rt_db = sg.update_passive_dhw_streaks(
        rt,
        wp_threeway_valve="Room",
        t_dhw_top_c=59.7,
        t_dhw_ntc_c=58.0,
        top_fresh=True,
        ntc_fresh=True,
        dhw_target_c=52.0,
        now_utc=t_leg0 + 17 * 60,
    )
    assert rt_db.legionella_above_60c_s == 960
    _assert_active_fields_untouched(rt_db)

    rt_rst = sg.update_passive_dhw_streaks(
        rt_db,
        wp_threeway_valve="Room",
        t_dhw_top_c=59.4,
        t_dhw_ntc_c=58.0,
        top_fresh=True,
        ntc_fresh=True,
        dhw_target_c=52.0,
        now_utc=t_leg0 + 18 * 60,
    )
    assert rt_rst.legionella_above_60c_s == 0
    assert rt_rst.last_legionella_60c_utc == t_leg0 + 900
    _assert_active_fields_untouched(rt_rst)

    # 3. Tank resets hot streak; Tank -> Room completion edge stamps immediately.
    rt_tank = sg.update_passive_dhw_streaks(
        rt_rst,
        wp_threeway_valve="Tank",
        t_dhw_top_c=53.0,
        t_dhw_ntc_c=52.0,
        top_fresh=True,
        ntc_fresh=True,
        dhw_target_c=52.0,
        now_utc=t_leg0 + 19 * 60,
    )
    assert rt_tank.dhw_hot_streak_s == 0
    _assert_active_fields_untouched(rt_tank)

    t_done = t_leg0 + 20 * 60
    rt_done = sg.update_passive_dhw_streaks(
        rt_tank,
        wp_threeway_valve="Room",
        t_dhw_top_c=52.5,
        t_dhw_ntc_c=51.5,
        top_fresh=True,
        ntc_fresh=True,
        dhw_target_c=52.0,
        now_utc=t_done,
        tank_just_completed=True,
    )
    assert rt_done.last_dhw_completed_utc == t_done
    assert rt_done.dhw_hot_streak_s == sg.DHW_HOT_SKIP_HOLD_S
    _assert_active_fields_untouched(rt_done)


# ============================================================================
# 2. dhw_planner — Decisions 1 & 3, P0-5, P0-11, Rolling Window, Choice-I, CV
# ============================================================================


def test_dhw_decision_1_strategy_a_only_and_tank_physics() -> None:
    """Decision 1: Strategy A only; verifies 1-node tank physics & durations."""
    assert set(get_args(l2.DhwOperatingModeIntent)) == {
        "heat_only",
        "heat_dhw",
        "dhw_only",
    }
    assert not hasattr(l2.UserPlannerOptions(), "dhw_control_strategy")
    assert not hasattr(l2.UserPlannerOptions(), "fixed_supply_temp_c")

    assert dp.estimate_effective_tank_temp_c(
        _dhw_live(t_top=50.0, t_bot=40.0)
    ) == pytest.approx(46.0)
    assert dp.estimate_effective_tank_temp_c(
        _dhw_live(t_top=50.0, t_bot=None)
    ) == pytest.approx(48.5)
    assert dp.estimate_effective_tank_temp_c(
        _dhw_live(t_top=50.0, top_fresh=False, t_ntc=43.0)
    ) == pytest.approx(43.0)
    assert dp.project_tank_temp_c(50.0, 6.0) == pytest.approx(48.02)
    assert dp.project_tank_temp_c(21.0, 10.0) == pytest.approx(20.0)
    assert dp.estimate_dhw_run_slots(41.0, 52.0, 2.0)[0] == 4
    assert dp.estimate_dhw_run_slots(34.0, 52.0, 2.0)[0] == 6
    assert dp.estimate_dhw_run_slots(41.0, 56.0, 2.0)[0] == 6
    assert dp.estimate_dhw_run_slots(46.0, 50.0, 0.0)[0] == 3


def test_dhw_decision_3_no_nocturnal_43c_morning_safety_net() -> None:
    """Decision 3: Cold tank (< 43 °C) at 02:00 still waits for cheap afternoon."""
    twin = _StubTwin()
    opts = l2.UserPlannerOptions()
    t0 = _cet_ts(2026, 1, 12, 2, 0)  # 02:00 local
    # 02:00-14:00 (48 slots) expensive 0.35, 14:00-16:00 (8 slots) cheap 0.02.
    prices = [0.35] * 48 + [0.02] * 8 + [0.35] * 8
    forecast = _make_horizon(t0, 64, prices=prices)
    live = _dhw_live(t_top=39.5, t_bot=35.0, t_ntc=38.5)  # < 43 °C!
    rt = l2.DhwRuntimeState(last_dhw_completed_utc=t0 - 12 * 3600)  # 28h cap = 18:00
    cv_ev = _MockCvEvaluator(forecast, preferred_block=(0, 4))

    comb = dp.plan_dhw_and_cv(
        forecast=forecast,
        twin=twin,
        dhw_live=live,
        dhw_rt=rt,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=cv_ev,
        now_utc=t0,
    )
    assert comb.dhw_plan.action == "schedule_wp"
    assert comb.dhw_plan.block is not None
    # Must NOT clamp to before 07:00 (slot < 20); picks cheap 14:00-16:00 window!
    assert 48 <= comb.dhw_plan.block.start_slot <= 50
    assert comb.dhw_plan.block.end_slot <= 56


def test_dhw_p0_5_panasonic_8k_force_pulse_and_p0_11_offline_guests() -> None:
    """Fixes P0-5 (8 K force pulse at 46/52 °C) & P0-11 (offline HeishaMon backup)."""
    # P0-5: Tank at 46 °C vs target 52 °C (> 52 - 8 = 44 °C) needs wp_force_dhw!
    assert dp.needs_dhw_force_pulse(_dhw_live(t_ntc=46.0), 52.0) is True
    assert dp.needs_dhw_force_pulse(_dhw_live(t_ntc=43.5), 52.0) is False
    assert (
        dp.needs_dhw_force_pulse(_dhw_live(t_ntc=40.0, ntc_fresh=False), 52.0) is True
    )
    assert dp.needs_dhw_force_pulse(_dhw_live(t_ntc=46.0, valve="Tank"), 52.0) is False

    # End-to-end check inside plan_dhw_and_cv: start_slot==0 -> force_pulse_needed=True.
    t0 = _cet_ts(2026, 1, 12, 13, 0)
    forecast = _make_horizon(t0, 24, prices=[0.01] * 3 + [0.30] * 21)
    comb = dp.plan_dhw_and_cv(
        forecast=forecast,
        twin=_StubTwin(),
        dhw_live=_dhw_live(t_top=46.5, t_bot=44.0, t_ntc=46.0),
        dhw_rt=l2.DhwRuntimeState(last_dhw_completed_utc=t0 - 20 * 3600),
        mode=_mode_snap(_MODE.SLIM),
        options=l2.UserPlannerOptions(),
        evaluate_cv=_MockCvEvaluator(forecast, preferred_block=(12, 16)),
        now_utc=t0,
    )
    assert comb.dhw_plan.block is not None
    assert comb.dhw_plan.block.start_slot == 0
    assert comb.dhw_plan.force_pulse_needed is True

    # P0-11: Guests ON -> saves 52.0 & requests 56.0; offline HeishaMon (None)
    # MUST preserve saved_dhw_target_c=52.0 without emitting any write!
    opts = l2.UserPlannerOptions()
    g_on = dp.resolve_guests_dhw_target(
        _dhw_live(target_c=52.0),
        guests_active=True,
        guests_until_utc=t0 + 86400,
        saved_dhw_target_c=None,
        options=opts,
        now_utc=t0,
    )
    assert g_on.effective_target_c == 56.0
    assert g_on.saved_dhw_target_c == 52.0
    assert g_on.pending_target_write_c == 56.0

    g_offline_on = dp.resolve_guests_dhw_target(
        _dhw_live(target_c=None),
        guests_active=True,
        guests_until_utc=t0 + 86400,
        saved_dhw_target_c=g_on.saved_dhw_target_c,
        options=opts,
        now_utc=t0 + 60,
    )
    assert g_offline_on.saved_dhw_target_c == 52.0
    assert g_offline_on.effective_target_c == 56.0
    assert g_offline_on.pending_target_write_c is None

    g_offline_off = dp.resolve_guests_dhw_target(
        _dhw_live(target_c=None),
        guests_active=False,
        guests_until_utc=None,
        saved_dhw_target_c=g_on.saved_dhw_target_c,
        options=opts,
        now_utc=t0 + 120,
    )
    assert g_offline_off.saved_dhw_target_c == 52.0
    assert g_offline_off.effective_target_c == 52.0
    assert g_offline_off.pending_target_write_c is None

    # Online restore: writes 52.0 while live is 56.0, clears backup once confirmed.
    g_restore = dp.resolve_guests_dhw_target(
        _dhw_live(target_c=56.0),
        guests_active=False,
        guests_until_utc=None,
        saved_dhw_target_c=52.0,
        options=opts,
        now_utc=t0 + 180,
    )
    assert g_restore.pending_target_write_c == 52.0
    assert g_restore.saved_dhw_target_c == 52.0
    g_done = dp.resolve_guests_dhw_target(
        _dhw_live(target_c=52.0),
        guests_active=False,
        guests_until_utc=None,
        saved_dhw_target_c=52.0,
        options=opts,
        now_utc=t0 + 240,
    )
    assert g_done.saved_dhw_target_c is None
    assert g_done.pending_target_write_c is None


def test_dhw_rolling_12_28h_window_and_choice_i_cop_monotone_scoring() -> None:
    """Verifies rolling 12..28 h cap, overdue force, and Choice-I p <= 0 COP order."""
    twin = _StubTwin()
    opts = l2.UserPlannerOptions()

    # Choice-I monotonicity across [-1.0, +2.0], C0 continuity, -0.15 clamp,
    # and exact parity with shared `planner_objective.effective_heat_price_ct_kwh`.
    for p in (-1.0, -0.40, -0.15, -0.05, 0.0, 0.05, 0.30, 2.0):
        assert dp.dhw_heat_price_ct_kwh(p, 2.1) < dp.dhw_heat_price_ct_kwh(p, 1.5)
        for cop in (1.0, 1.5, 2.0, 2.8, 3.5):
            assert dp.dhw_heat_price_ct_kwh(p, cop) == pytest.approx(
                planner_objective.effective_heat_price_ct_kwh(
                    p, cop, cop_ref=dp.DHW_COP_REF
                ),
                abs=1e-12,
            )
    assert dp.dhw_heat_price_ct_kwh(-1e-9, 2.0) == pytest.approx(
        dp.dhw_heat_price_ct_kwh(1e-9, 2.0), abs=1e-6
    )
    assert dp.dhw_heat_price_ct_kwh(-0.40, 1.8) == pytest.approx(
        dp.dhw_heat_price_ct_kwh(-0.15, 1.8)
    )

    # Equal negative price (-0.05): warmer (+10 °C, 70% RH) beats cold (+1 °C, 92%).
    t0 = _cet_ts(2026, 1, 12, 12, 0)
    prices = [0.15] * 4 + [-0.05] * 4 + [0.15] * 4 + [-0.05] * 4 + [0.15] * 8
    t_outs = [5.0] * 4 + [1.0] * 4 + [5.0] * 4 + [10.0] * 4 + [5.0] * 8
    rhs = [80.0] * 4 + [92.0] * 4 + [80.0] * 4 + [70.0] * 4 + [80.0] * 8
    f_neg = _make_horizon(t0, 24, prices=prices, t_outs=t_outs, rhs=rhs)
    live_44 = _dhw_live(t_top=46.0, t_bot=42.0, t_ntc=44.0)  # 4-slot run across window
    comb_neg = dp.plan_dhw_and_cv(
        forecast=f_neg,
        twin=twin,
        dhw_live=live_44,
        dhw_rt=l2.DhwRuntimeState(last_dhw_completed_utc=t0 - 20 * 3600),
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_neg, preferred_block=(20, 24)),
        now_utc=t0,
    )
    assert comb_neg.dhw_plan.block is not None
    assert comb_neg.dhw_plan.block.start_slot == 12  # Higher COP slot wins!

    # Rolling 28 h cap: last completed 24 h ago -> MUST finish within 4 h (slot <= 16)
    # even when slots 60..63 are cheap!
    t_cap = _cet_ts(2026, 1, 11, 2, 0)
    last_done = t_cap - 24 * 3600
    f_cap = _make_horizon(t_cap, 96, prices=[0.30] * 60 + [0.01] * 36)
    comb_cap = dp.plan_dhw_and_cv(
        forecast=f_cap,
        twin=twin,
        dhw_live=_dhw_live(),
        dhw_rt=l2.DhwRuntimeState(last_dhw_completed_utc=last_done),
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_cap, preferred_block=(40, 48)),
        now_utc=t_cap,
    )
    assert comb_cap.dhw_plan.block is not None
    assert comb_cap.dhw_plan.block.end_utc <= last_done + dp.DHW_MAX_INTERVAL_S
    assert comb_cap.dhw_plan.max_interval_forced is False

    # Already > 28 h elapsed -> immediate forced start at slot 0.
    comb_force = dp.plan_dhw_and_cv(
        forecast=f_cap,
        twin=twin,
        dhw_live=_dhw_live(),
        dhw_rt=l2.DhwRuntimeState(last_dhw_completed_utc=t_cap - 29 * 3600),
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_cap, preferred_block=(40, 48)),
        now_utc=t_cap,
    )
    assert comb_force.dhw_plan.max_interval_forced is True
    assert comb_force.dhw_plan.block is not None
    assert comb_force.dhw_plan.block.start_slot == 0

    # Min interval (< 12 h) skips when horizon ends before t_min.
    f_short = _make_horizon(t_cap, 12, default_price=0.05)
    comb_min = dp.plan_dhw_and_cv(
        forecast=f_short,
        twin=twin,
        dhw_live=_dhw_live(),
        dhw_rt=l2.DhwRuntimeState(last_dhw_completed_utc=t_cap - 2 * 3600),
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_short, preferred_block=(0, 4)),
        now_utc=t_cap,
    )
    assert comb_min.dhw_plan.action == "skip_min_interval"


def test_dhw_1_pass_vs_max_2_overlap_re_evals_and_hysteresis() -> None:
    """Verifies 1 CV call when disjoint vs <= 3 (1 + max 2) on overlap."""
    twin = _StubTwin()
    opts = l2.UserPlannerOptions()
    t0 = _cet_ts(2026, 1, 12, 12, 0)
    # Slots 6..9 cheapest (0.035), slots 12..15 second diverse candidate (0.045)
    # strictly outside preferred CV block 4..10 (or separated by expensive 10..11).
    prices = (
        [0.25] * 4 + [0.05] * 2 + [0.035] * 4 + [0.08] * 2 + [0.045] * 4 + [0.25] * 16
    )
    forecast = _make_horizon(t0, 32, prices=prices)
    live_44 = _dhw_live(t_top=46.0, t_bot=42.0, t_ntc=44.0)
    rt = l2.DhwRuntimeState(last_dhw_completed_utc=t0 - 20 * 3600)

    # Disjoint CV (slots 20..28): exactly 1 CV evaluation call!
    ev_fast = _MockCvEvaluator(forecast, preferred_block=(20, 28))
    comb_fast = dp.plan_dhw_and_cv(
        forecast=forecast,
        twin=twin,
        dhw_live=live_44,
        dhw_rt=rt,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=ev_fast,
        now_utc=t0,
    )
    assert comb_fast.cv_eval_calls == 1
    assert len(ev_fast.calls) == 1
    assert comb_fast.dhw_plan.block is not None
    assert comb_fast.dhw_plan.block.start_slot == 6
    assert all(comb_fast.day_plan.slots[k].dhw_reserved for k in range(6, 10))

    # Overlapping CV (slots 4..12) with +15 ct penalty: 1 + 2 = 3 calls, -> slot 12!
    ev_ov = _MockCvEvaluator(forecast, preferred_block=(4, 12), overlap_penalty_ct=15.0)
    comb_ov = dp.plan_dhw_and_cv(
        forecast=forecast,
        twin=twin,
        dhw_live=live_44,
        dhw_rt=rt,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=ev_ov,
        now_utc=t0,
    )
    assert comb_ov.cv_eval_calls == 3  # 1 unconstrained + max 2 masked re-evals
    assert comb_ov.dhw_plan.block is not None
    assert comb_ov.dhw_plan.block.start_slot == 12
    assert all(
        comb_ov.day_plan.slots[k].dhw_reserved
        and not comb_ov.day_plan.slots[k].wp_active
        for k in range(12, 16)
    )

    # Dimension purity (ct vs eur): small +1.0 ct CV penalty keeps cheaper DHW slot 6!
    comb_keep6 = dp.plan_dhw_and_cv(
        forecast=forecast,
        twin=twin,
        dhw_live=live_44,
        dhw_rt=rt,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(
            forecast, preferred_block=(4, 12), overlap_penalty_ct=1.0
        ),
        now_utc=t0,
    )
    assert comb_keep6.dhw_plan.block is not None
    assert comb_keep6.dhw_plan.block.start_slot == 6

    # Receding-horizon -2.0 ct hysteresis holds previous_dhw_plan when delta < 2 ct.
    prev_blk = l2.ScheduledBlock(
        12, 16, forecast.slots[12].ts_utc, forecast.slots[16].ts_utc
    )
    prev_plan = l2.DhwPlan(
        action="schedule_wp",
        reason=_RC.DHW_PLANNED,
        target_temp_c=52.0,
        guest_mode_active=False,
        block=prev_blk,
    )
    comb_hys = dp.plan_dhw_and_cv(
        forecast=forecast,
        twin=_StubTwin(fixed_cop_dhw=2.5),
        dhw_live=_dhw_live(t_top=45.5, t_bot=41.5, t_ntc=43.5),
        dhw_rt=rt,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(forecast, preferred_block=(24, 28)),
        now_utc=t0,
        previous_dhw_plan=prev_plan,
    )
    assert comb_hys.dhw_plan.block is not None
    assert comb_hys.dhw_plan.block.start_slot == 12

    # Fix P1-1: Switching SLIM -> BASIS (or fallback_basis) MUST bypass hysteresis
    # and snap to the 13:00 local anchor instead of sticking to an old cheap night plan!
    t_night = _cet_ts(2026, 1, 12, 3, 0)  # 03:00 CET -> 13:00 CET is slot 40
    prices_night = [-0.05] * 8 + [0.35] * 48
    f_night = _make_horizon(t_night, 56, prices=prices_night)
    # 14 h since last DHW -> t_min=03:00 (slot 0), 28 h deadline=17:00 (slot 56),
    # so both the 03:00 cheap night window and the 13:00 BASIS anchor are feasible.
    rt_night = l2.DhwRuntimeState(last_dhw_completed_utc=t_night - 14 * 3600)
    live_night = _dhw_live(t_top=46.0, t_bot=42.0, t_ntc=44.0)
    comb_slim_night = dp.plan_dhw_and_cv(
        forecast=f_night,
        twin=twin,
        dhw_live=live_night,
        dhw_rt=rt_night,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_night, preferred_block=(48, 52)),
        now_utc=t_night,
    )
    assert comb_slim_night.dhw_plan.block is not None
    assert comb_slim_night.dhw_plan.block.start_slot < 8  # Cheap night slot in SLIM

    for basis_mode in (
        _mode_snap(_MODE.BASIS),
        _mode_snap(_MODE.SLIM, fallback_basis=True),
    ):
        comb_basis_switch = dp.plan_dhw_and_cv(
            forecast=f_night,
            twin=twin,
            dhw_live=live_night,
            dhw_rt=rt_night,
            mode=basis_mode,
            options=opts,
            evaluate_cv=_MockCvEvaluator(f_night, preferred_block=(48, 52)),
            now_utc=t_night,
            previous_dhw_plan=comb_slim_night.dhw_plan,
        )
        assert comb_basis_switch.dhw_plan.block is not None
        assert comb_basis_switch.dhw_plan.block.start_slot == 40  # 13:00 CET anchor!


def test_dhw_vacation_7d_return_two_stage_and_weekly_legionella() -> None:
    """Tests >7d vacation vs return_utc, 2-stage return, 7d-skip, and p<0 norm."""
    opts = l2.UserPlannerOptions()
    twin = _StubTwin()

    # > 7d check evaluates against vacation_return_utc (not now_utc!).
    away_start = _cet_ts(2026, 1, 1, 10, 0)
    ret_10d = away_start + 10 * 86400
    ret_5d = away_start + 5 * 86400
    assert (
        dp.is_vacation_legionella_required(away_start, away_start - 3600, ret_10d)
        is True
    )
    assert (
        dp.is_vacation_legionella_required(away_start, away_start - 3600, ret_5d)
        is False
    )

    # 2-stage vacation return: tank cold (32 °C), return in 10 h after 10 d away ->
    # WP DHW runs first, then Sonoff Legionella starts strictly AFTER DHW end,
    # both completing before vacation_return_utc - 1 h!
    t0 = ret_10d - 10 * 3600
    f_vac = _make_horizon(t0, 48, default_price=0.15)
    comb_vac = dp.plan_dhw_and_cv(
        forecast=f_vac,
        twin=twin,
        dhw_live=_dhw_live(t_top=33.0, t_bot=30.0, t_ntc=32.0),
        dhw_rt=l2.DhwRuntimeState(last_legionella_60c_utc=away_start - 3600),
        mode=_mode_snap(_MODE.AFWEZIG),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_vac, preferred_block=(0, 0)),
        now_utc=t0,
        away_started_utc=away_start,
        vacation_return_utc=ret_10d,
    )
    assert comb_vac.dhw_plan.action == "schedule_wp"
    assert comb_vac.legionella_plan.action == "schedule_sonoff"
    assert comb_vac.dhw_plan.block is not None
    assert comb_vac.legionella_plan.block is not None
    assert comb_vac.legionella_plan.block.start_utc >= comb_vac.dhw_plan.block.end_utc
    assert comb_vac.legionella_plan.block.end_utc <= ret_10d - 3600

    # Once vacation WP DHW has already completed inside the return window, do NOT
    # re-schedule WP DHW (which blocks CV preheat), while still allowing Stage-2 Sonoff!
    t_after_dhw = ret_10d - 2 * 3600
    f_after = _make_horizon(t_after_dhw, 16, default_price=0.15)
    comb_done = dp.plan_dhw_and_cv(
        forecast=f_after,
        twin=twin,
        dhw_live=_dhw_live(t_top=52.5, t_bot=49.0, t_ntc=51.8),
        dhw_rt=l2.DhwRuntimeState(
            last_dhw_completed_utc=t_after_dhw - 600,
            last_legionella_60c_utc=away_start - 3600,
        ),
        mode=_mode_snap(_MODE.AFWEZIG),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_after, preferred_block=(0, 4)),
        now_utc=t_after_dhw,
        away_started_utc=away_start,
        vacation_return_utc=ret_10d,
    )
    assert comb_done.dhw_plan.action in ("skip_min_interval", "skip_already_hot")
    assert comb_done.legionella_plan.action == "schedule_sonoff"

    # Weekly legionella 7d-skip when < 6 days (144 h) since last >= 60 °C.
    leg_skip = dp.plan_legionella(
        forecast=f_vac,
        dhw_live=_dhw_live(t_top=50.0, t_bot=47.0, t_ntc=49.0),
        dhw_rt=l2.DhwRuntimeState(last_legionella_60c_utc=t0 - 3 * 86400),
        mode=_mode_snap(_MODE.SLIM),
        dhw_plan=l2.DhwPlan(
            action="skip_min_interval",
            reason=_RC.DHW_SKIPPED_INTERVAL,
            target_temp_c=52.0,
            guest_mode_active=False,
        ),
        options=opts,
        now_utc=t0,
    )
    assert leg_skip.action == "skip_recent_60c"
    assert leg_skip.reason is _RC.LEGIONELLA_SKIPPED_7D

    # Negative-price normalization (`p_kaal < 0`): flat -0.10 €/kWh must pick the
    # earliest slot (fixed e_nom + time tiebreaker), NOT defer for a colder/longer run!
    f_neg = _make_horizon(t0, 32, default_price=-0.10)
    leg_neg = dp.plan_legionella(
        forecast=f_neg,
        dhw_live=_dhw_live(t_top=51.0, t_bot=49.0, t_ntc=50.0),
        dhw_rt=l2.DhwRuntimeState(last_legionella_60c_utc=t0 - 7 * 86400),
        mode=_mode_snap(_MODE.SLIM),
        dhw_plan=l2.DhwPlan(
            action="skip_min_interval",
            reason=_RC.DHW_SKIPPED_INTERVAL,
            target_temp_c=52.0,
            guest_mode_active=False,
        ),
        options=opts,
        now_utc=t0,
    )
    assert leg_neg.action == "schedule_sonoff"
    assert leg_neg.block is not None
    assert leg_neg.block.start_slot == 0


def test_dhw_and_legionella_guard_states_basis_and_active_holds() -> None:
    """Tests hold_active_wp, skip_already_hot, cv_active_run_s, BASIS, & guards."""
    opts = l2.UserPlannerOptions(min_run_s=3600)
    twin = _StubTwin()
    t0 = _cet_ts(2026, 1, 11, 10, 0)  # Sunday 10:00 CET
    f48 = _make_horizon(t0, 48, prices=[0.01] * 4 + [0.25] * 44)
    rt_ready = l2.DhwRuntimeState(last_dhw_completed_utc=t0 - 20 * 3600)

    # Active Tank -> hold_active_wp; skip_already_hot at >= target - 1 & streak >= 300s.
    c_tank = dp.plan_dhw_and_cv(
        forecast=f48,
        twin=twin,
        dhw_live=_dhw_live(valve="Tank"),
        dhw_rt=rt_ready,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f48, preferred_block=(20, 24)),
        now_utc=t0,
    )
    assert c_tank.dhw_plan.action == "hold_active_wp"
    assert c_tank.dhw_plan.block is not None
    assert c_tank.dhw_plan.block.start_slot == 0

    c_hot = dp.plan_dhw_and_cv(
        forecast=f48,
        twin=twin,
        dhw_live=_dhw_live(t_top=51.5, t_bot=49.0, t_ntc=51.0),
        dhw_rt=l2.DhwRuntimeState(dhw_hot_streak_s=300),
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f48, preferred_block=(20, 24)),
        now_utc=t0,
    )
    assert c_hot.dhw_plan.action == "skip_already_hot"

    # Active CV < min_run_s (1500 s -> 35 min left -> s_guard = 3 slots).
    c_cvg = dp.plan_dhw_and_cv(
        forecast=f48,
        twin=twin,
        dhw_live=_dhw_live(),
        dhw_rt=rt_ready,
        mode=_mode_snap(_MODE.SLIM),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f48, preferred_block=(20, 24)),
        now_utc=t0,
        cv_active_run_s=1500,
    )
    assert c_cvg.dhw_plan.block is not None
    assert c_cvg.dhw_plan.block.start_slot >= 3

    # AFWEZIG without return date -> both skip_away; ZOMER disables buffer harvest.
    c_away = dp.plan_dhw_and_cv(
        forecast=f48,
        twin=twin,
        dhw_live=_dhw_live(),
        dhw_rt=rt_ready,
        mode=_mode_snap(_MODE.AFWEZIG),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f48, preferred_block=(0, 0)),
        now_utc=t0,
        vacation_return_utc=None,
    )
    assert c_away.dhw_plan.action == "skip_away"
    assert c_away.legionella_plan.action == "skip_away"

    c_zom = dp.plan_dhw_and_cv(
        forecast=f48,
        twin=twin,
        dhw_live=_dhw_live(),
        dhw_rt=rt_ready,
        mode=_mode_snap(_MODE.ZOMER),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f48, preferred_block=(0, 0)),
        now_utc=t0,
    )
    assert c_zom.buffer_harvesting_allowed is False

    # BASIS anchors DHW near 13:00 (slot 12) and Legionella near Sun 14:00 (slot 16).
    c_bas = dp.plan_dhw_and_cv(
        forecast=f48,
        twin=twin,
        dhw_live=_dhw_live(t_top=49.5, t_bot=47.0, t_ntc=48.5),
        dhw_rt=l2.DhwRuntimeState(
            last_dhw_completed_utc=t0 - 20 * 3600,
            last_legionella_60c_utc=t0 - 7 * 86400,
        ),
        mode=_mode_snap(_MODE.BASIS),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f48, preferred_block=(24, 28)),
        now_utc=t0,
    )
    assert c_bas.dhw_plan.block is not None
    assert c_bas.dhw_plan.block.start_slot == 12
    assert c_bas.legionella_plan.action == "schedule_sonoff"
    assert c_bas.legionella_plan.block is not None
    assert c_bas.legionella_plan.block.start_slot >= c_bas.dhw_plan.block.end_slot

    # Legionella guard states: fault_watchdog, wait_preheat_wp, hold_active_sonoff.
    no_dhw = l2.DhwPlan(
        action="skip_min_interval",
        reason=_RC.DHW_SKIPPED_INTERVAL,
        target_temp_c=52.0,
        guest_mode_active=False,
    )
    assert (
        dp.plan_legionella(
            forecast=f48,
            dhw_live=_dhw_live(),
            dhw_rt=l2.DhwRuntimeState(
                legionella_watchdog_fault=True, legionella_lockout_until_utc=t0 + 3600
            ),
            mode=_mode_snap(_MODE.SLIM),
            dhw_plan=no_dhw,
            options=opts,
            now_utc=t0,
        ).action
        == "fault_watchdog"
    )
    assert (
        dp.plan_legionella(
            forecast=f48,
            dhw_live=_dhw_live(t_top=44.0, t_bot=40.0, t_ntc=42.0),
            dhw_rt=l2.DhwRuntimeState(last_legionella_60c_utc=t0 - 7 * 86400),
            mode=_mode_snap(_MODE.SLIM),
            dhw_plan=no_dhw,
            options=opts,
            now_utc=t0,
        ).action
        == "wait_preheat_wp"
    )
    assert (
        dp.plan_legionella(
            forecast=f48,
            dhw_live=_dhw_live(t_top=56.0, t_bot=54.0, t_ntc=55.0, sonoff_on=True),
            dhw_rt=l2.DhwRuntimeState(
                legionella_owned_by_bb=True, sonoff_started_utc=t0 - 600
            ),
            mode=_mode_snap(_MODE.SLIM),
            dhw_plan=no_dhw,
            options=opts,
            now_utc=t0,
        ).action
        == "hold_active_sonoff"
    )


def test_dhw_h6_vacation_return_stratified_tank_no_wait_preheat_deadlock() -> None:
    """Fix H6: Stratified cold tank (52/35 °C) or done preheat avoids deadlock."""
    opts = l2.UserPlannerOptions()
    twin = _StubTwin()
    away_start = _cet_ts(2026, 1, 1, 10, 0)
    ret_10d = away_start + 10 * 86400
    t_now = ret_10d - 3 * 3600
    f_vac = _make_horizon(t_now, 24, default_price=0.15)

    # 1. Stratified tank: t_top=52.0, t_bot=35.0 -> effective=45.2 < 48.0, t_ref=52.0!
    comb_strat = dp.plan_dhw_and_cv(
        forecast=f_vac,
        twin=twin,
        dhw_live=_dhw_live(t_top=52.0, t_bot=35.0, t_ntc=51.5),
        dhw_rt=l2.DhwRuntimeState(
            dhw_hot_streak_s=300,
            last_legionella_60c_utc=away_start - 3600,
        ),
        mode=_mode_snap(_MODE.AFWEZIG),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_vac, preferred_block=(0, 0)),
        now_utc=t_now,
        away_started_utc=away_start,
        vacation_return_utc=ret_10d,
    )
    assert comb_strat.dhw_plan.action == "skip_already_hot"
    assert comb_strat.legionella_plan.action == "schedule_sonoff"
    assert comb_strat.legionella_plan.requires_wp_preheat_first is False

    # 2. WP DHW already completed in current vacation-return window even if t_top=46.5.
    comb_done = dp.plan_dhw_and_cv(
        forecast=f_vac,
        twin=twin,
        dhw_live=_dhw_live(t_top=46.5, t_bot=35.0, t_ntc=45.0),
        dhw_rt=l2.DhwRuntimeState(
            last_dhw_completed_utc=ret_10d - 5 * 3600,
            last_legionella_60c_utc=away_start - 3600,
        ),
        mode=_mode_snap(_MODE.AFWEZIG),
        options=opts,
        evaluate_cv=_MockCvEvaluator(f_vac, preferred_block=(0, 0)),
        now_utc=t_now,
        away_started_utc=away_start,
        vacation_return_utc=ret_10d,
    )
    assert comb_done.dhw_plan.action == "skip_min_interval"
    assert comb_done.legionella_plan.action == "schedule_sonoff"
    assert comb_done.legionella_plan.requires_wp_preheat_first is False


def test_sonoff_guard_m_stale_external_preserved_and_cutoff_before_power_fault() -> (
    None
):
    """Fix M: Stale sensors spare external Sonoff; >=cutoff beats <100 W power fault."""
    t0 = _cet_ts(2026, 1, 12, 13, 0)

    # 1. External Sonoff ON with stale DHW sensors -> NO turn-off, defers planned DHW!
    r_ext_stale = sg.step_sonoff_guard(
        l2.DhwRuntimeState(),
        legionella_requested=False,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=None,
        t_dhw_ntc_c=None,
        top_fresh=False,
        ntc_fresh=False,
        live_sonoff_on=True,
        owned_by_bb=False,
        sonoff_started_utc=None,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0,
    )
    assert r_ext_stale.sonoff_cmd is None
    assert r_ext_stale.owned_by_bb is False
    assert r_ext_stale.defer_planned_dhw is True

    # 2. Mechanical thermostat opens (0 W) right at 62.0 °C after grace -> ON_TARGET,
    #    NO false 12 h LEGIONELLA_FAULT lockout!
    rt_bb = l2.DhwRuntimeState(
        sonoff_started_utc=t0 - 1800,
        sonoff_run_elapsed_s=1800,
        legionella_owned_by_bb=True,
    )
    r_cut = sg.step_sonoff_guard(
        rt_bb,
        legionella_requested=True,
        wp_threeway_valve="Room",
        wp_internal_heater_on=False,
        wp_cooling_active=False,
        t_dhw_top_c=62.0,
        t_dhw_ntc_c=60.5,
        top_fresh=True,
        ntc_fresh=True,
        live_sonoff_on=True,
        owned_by_bb=True,
        sonoff_started_utc=t0 - 1800,
        dhw_target_c=52.0,
        cutoff_c=62.0,
        now_utc=t0,
        sonoff_power_w=0.0,
    )
    assert r_cut.sonoff_cmd is False
    assert r_cut.reason is _RC.ON_TARGET
    assert r_cut.dhw_runtime.legionella_session_latched is True
    assert r_cut.dhw_runtime.legionella_watchdog_fault is False
    assert r_cut.dhw_runtime.legionella_lockout_until_utc is None


def test_dhw_and_sonoff_ast_pure_python_boundaries() -> None:
    """Verifies zero HA/NumPy/SciPy/`engine` imports in sonoff_guard & dhw_planner."""
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    forbidden = {"homeassistant", "numpy", "scipy", "engine"}
    for fname in ("sonoff_guard.py", "dhw_planner.py"):
        tree = ast.parse((domain_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert set(node.module.split(".")).isdisjoint(forbidden)
                assert "engine" not in {a.name for a in node.names}
