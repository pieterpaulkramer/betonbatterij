"""Unit and regression tests for `domain/zone_arbiter.py` & `domain/hybrid_office.py`.

Covers 9-zone `ZoneDemand` sum-type arbitration (Path A, Path B, 3-step Sink-Gate,
P0-8, P1-5a/b/c), the 4-state `HybridOfficeController` (Decision 2a quiet assist,
P1-4a/b/c/d, MHI override, AC defrost, Away `-10 °C` frost fallback), and AST purity.
Runs 100% offline in pure Python (`"requirements": []`).
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from custom_components.betonbatterij.domain import (
    contracts,
    engine,
    hybrid_office,
    kpi_tracker,
    mhi_ac_guard,
    mode_controller,
    priors,
    schedule_projection,
    time_utils,
    zone_arbiter,
    zones,
)
from custom_components.betonbatterij.domain import layer2_contracts as l2

LIVE_24L_FLOWS: dict[str, float] = {
    "wk": 10.0,
    "gang": 4.0,
    "slaapkamer": 2.5,
    "badkamer": 1.2,
    "werkkamer_1e": 1.2,
    "kamer_1e_midden": 1.1,
    "kamer_1e_zuid": 1.1,
    "kantoor": 1.1,
    "badkamer_boven": 0.9,
    "logeerkamer": 0.9,
}

_ZK = zones.ZoneKey
_RC = l2.ReasonCode
_VK = l2.ValveIntentKind
_SRC = l2.SetpointSource
_MODE = l2.SystemMode
_OM = l2.OfficeMode


def _utc_ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    """Builds a UTC epoch timestamp [s]."""
    return int(
        datetime.datetime(
            year, month, day, hour, minute, tzinfo=datetime.UTC
        ).timestamp()
    )


class _SpyTwin:
    """Read-only `ThermalTwinProtocol` spy wrapping a frozen planning snapshot."""

    def __init__(self, inner: contracts.TwinPlanningSnapshot) -> None:
        self._inner = inner
        self.sink_calls: list[tuple[float, list[str], float | None]] = []
        self.tcap_min_calls: list[tuple[float, float]] = []
        self.preheat_calls: list[dict[str, Any]] = []

    @property
    def cop_params(self) -> contracts.CopParameters:
        return self._inner.cop_params

    @property
    def buffer_offsets(self) -> contracts.BufferSensorOffsets:
        return self._inner.buffer_offsets

    @property
    def param_epoch(self) -> int:
        return self._inner.param_epoch

    @property
    def latitude_deg(self) -> float:
        return self._inner.latitude_deg

    @property
    def longitude_deg(self) -> float:
        return self._inner.longitude_deg

    @property
    def pv_peak_kwp(self) -> float:
        return self._inner.pv_peak_kwp

    @property
    def pv_tilt_deg(self) -> float:
        return self._inner.pv_tilt_deg

    @property
    def pv_azimuth_deg(self) -> float:
        return self._inner.pv_azimuth_deg

    def get_interfloor_cache(self) -> Mapping[str, tuple[float, int]]:
        return self._inner.get_interfloor_cache()

    def get_zone_snapshot(self, zone: contracts.ZoneId) -> contracts.ZoneSnapshot:
        return self._inner.get_zone_snapshot(zone)

    def simulate_step(
        self,
        zone: contracts.ZoneId,
        state: contracts.ThermalState | None,
        exog: contracts.ExogenousStepInput,
        actuator: contracts.ActuatorStepInput | None = None,
        dt_s: float = 300.0,
        step_index: int = 0,
    ) -> contracts.SimulationStepResult:
        return self._inner.simulate_step(zone, state, exog, actuator, dt_s, step_index)

    def simulate_horizon(
        self,
        zone: contracts.ZoneId,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        actuators: (
            Sequence[contracts.ActuatorStepInput] | contracts.ActuatorStepInput | None
        ) = None,
        initial_state: contracts.ThermalState | None = None,
        dt_s: float = 300.0,
    ) -> list[contracts.SimulationStepResult]:
        return self._inner.simulate_horizon(
            zone, exog_forecast, actuators, initial_state, dt_s
        )

    def compile_horizon_stepper(
        self,
        zone: contracts.ZoneId,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        dt_s: float = 900.0,
    ) -> contracts.CompiledHorizonStepper:
        return self._inner.compile_horizon_stepper(zone, exog_forecast, dt_s)

    def estimate_coast_duration(
        self,
        zone: contracts.ZoneId,
        floor_temp_min_air_c: float,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        initial_state: contracts.ThermalState | None = None,
        dt_s: float = 300.0,
    ) -> contracts.CoastEstimate:
        return self._inner.estimate_coast_duration(
            zone, floor_temp_min_air_c, exog_forecast, initial_state, dt_s
        )

    def estimate_preheat_lead_time(
        self,
        zone: contracts.ZoneId,
        target_temp_c: float,
        exog_forecast: Sequence[contracts.ExogenousStepInput],
        t_supply_sec_c: float = 30.0,
        q_fh_max_w: float | None = None,
        p_el_ac_w: float = 0.0,
        initial_state: contracts.ThermalState | None = None,
        max_surface_temp_c: float = 27.5,
        dt_s: float = 300.0,
    ) -> contracts.PreheatEstimate:
        self.preheat_calls.append(
            {
                "zone": zone,
                "target_temp_c": target_temp_c,
                "t_supply_sec_c": t_supply_sec_c,
                "q_fh_max_w": q_fh_max_w,
                "p_el_ac_w": p_el_ac_w,
                "max_surface_temp_c": max_surface_temp_c,
                "dt_s": dt_s,
            }
        )
        return self._inner.estimate_preheat_lead_time(
            zone=zone,
            target_temp_c=target_temp_c,
            exog_forecast=exog_forecast,
            t_supply_sec_c=t_supply_sec_c,
            q_fh_max_w=q_fh_max_w,
            p_el_ac_w=p_el_ac_w,
            initial_state=initial_state,
            max_surface_temp_c=max_surface_temp_c,
            dt_s=dt_s,
        )

    def tcap_min_thermal_power_w(self, t_out_c: float, t_sup_c: float) -> float:
        self.tcap_min_calls.append((float(t_out_c), float(t_sup_c)))
        return self._inner.tcap_min_thermal_power_w(t_out_c, t_sup_c)

    def estimate_total_sink_capacity_w(
        self,
        t_supply_sec_c: float,
        open_zones: Sequence[str] | Mapping[str, float],
        v_prim_l_min: float | None = None,
        *,
        apply_regime2_mixing: bool | None = None,
    ) -> float:
        zlist = (
            list(open_zones.keys())
            if isinstance(open_zones, Mapping)
            else list(open_zones)
        )
        self.sink_calls.append((float(t_supply_sec_c), zlist, v_prim_l_min))
        return self._inner.estimate_total_sink_capacity_w(
            t_supply_sec_c,
            open_zones,
            v_prim_l_min,
            apply_regime2_mixing=apply_regime2_mixing,
        )

    def predict_cop_cv(
        self, t_out_c: float, t_sup_c: float, rh_out_pct: float = 80.0
    ) -> float:
        return self._inner.predict_cop_cv(t_out_c, t_sup_c, rh_out_pct)

    def predict_cop_cv_grid(
        self,
        t_out_c: float,
        rh_out_pct: float,
        t_sup_values: Sequence[float],
    ) -> tuple[float, ...]:
        return self._inner.predict_cop_cv_grid(t_out_c, rh_out_pct, t_sup_values)

    def predict_cop_dhw(
        self,
        t_out_c: float,
        t_dhw_start_c: float,
        t_dhw_target_c: float,
        rh_out_pct: float = 80.0,
    ) -> float:
        return self._inner.predict_cop_dhw(
            t_out_c, t_dhw_start_c, t_dhw_target_c, rh_out_pct
        )

    def get_unmodeled_floor_proxies(self) -> dict[str, float]:
        return self._inner.get_unmodeled_floor_proxies()

    def get_flow_rates_l_min(self) -> dict[str, float]:
        return self._inner.get_flow_rates_l_min()

    def effective_k_hx_by_group_w_k(self) -> Mapping[str, float]:
        return self._inner.effective_k_hx_by_group_w_k()

    def zone_flow_l_min(self, zone_key: str) -> float:
        return self._inner.zone_flow_l_min(zone_key)

    def capture_planning_snapshot(self) -> contracts.TwinPlanningSnapshot:
        return self._inner.capture_planning_snapshot()

    def export_solver_model(
        self, zone: contracts.ZoneId, dt_s: float = 1800.0
    ) -> contracts.LinearizedDiscreteModel:
        return self._inner.export_solver_model(zone, dt_s)


def _make_twin(
    *,
    t_air_wk: float = 19.5,
    t_floor_wk: float = 20.5,
    t_air_kt: float = 18.0,
    t_floor_kt: float = 18.5,
    proxies: Mapping[str, float] | None = None,
) -> _SpyTwin:
    """Builds a real `DigitalTwinEngine` snapshot wrapped in `_SpyTwin`."""
    eng = engine.DigitalTwinEngine(
        flow_rates_l_min=dict(LIVE_24L_FLOWS),
        k_hx_by_group_w_k=dict(priors.DAY1_K_HX_BY_GROUP_W_K),
    )
    eng.estimator_wk.state = contracts.ThermalState(t_air_wk, t_floor_wk, 0.0)
    eng.estimator_kt.state = contracts.ThermalState(t_air_kt, t_floor_kt, 0.0)
    for g in eng.hydraulics.t_floor_proxy_c:
        eng.hydraulics.t_floor_proxy_c[g] = 19.0
    if proxies is not None:
        for g, val in proxies.items():
            eng.hydraulics.t_floor_proxy_c[g] = float(val)
    return _SpyTwin(eng.capture_planning_snapshot())


def _target(
    t_set_c: float,
    *,
    t_comfort_day_c: float | None = None,
    source: l2.SetpointSource = _SRC.SCHEDULE_ACTIVE,
    reason: l2.ReasonCode = _RC.SCHEDULE_ACTIVE,
    bathroom_bonus_allowed: bool = False,
    preheat_urgent: bool = False,
    preheat_bundled_window: bool = False,
    override_until_utc: int | None = None,
) -> l2.ActiveTarget:
    return l2.ActiveTarget(
        t_set_c=t_set_c,
        t_comfort_day_c=t_set_c if t_comfort_day_c is None else t_comfort_day_c,
        source=source,
        reason=reason,
        bathroom_bonus_allowed=bathroom_bonus_allowed,
        preheat_urgent=preheat_urgent,
        preheat_bundled_window=preheat_bundled_window,
        override_until_utc=override_until_utc,
    )


def _live(
    zk: zones.ZoneKey,
    *,
    t_air_c: float | None = 20.0,
    sensor_stale: bool = False,
    manifold_offline: bool = False,
    valve_open: bool = False,
    hvac_off: bool = False,
) -> l2.ZoneLiveState:
    return l2.ZoneLiveState(
        zone_key=zk,
        t_air_c=t_air_c,
        sensor_stale=sensor_stale,
        manifold_offline=manifold_offline,
        valve_open=valve_open,
        hvac_off=hvac_off,
    )


def _default_9(
    *,
    air: Mapping[zones.ZoneKey, float | None] | None = None,
    demands: Mapping[zones.ZoneKey, l2.ZoneDemand] | None = None,
    live: Mapping[zones.ZoneKey, l2.ZoneLiveState] | None = None,
    bonus_allowed: bool = True,
) -> tuple[dict[zones.ZoneKey, l2.ZoneDemand], dict[zones.ZoneKey, l2.ZoneLiveState]]:
    """Builds warm, satisfied default `ZoneDemand` & `ZoneLiveState` maps."""
    profiles = l2.default_zone_profiles()
    out_d: dict[zones.ZoneKey, l2.ZoneDemand] = {}
    out_l: dict[zones.ZoneKey, l2.ZoneLiveState] = {}
    for zk in zones.CANONICAL_ZONE_KEYS:
        prof = profiles[zk]
        out_d[zk] = _target(
            prof.comfort_temp_c,
            bathroom_bonus_allowed=(bonus_allowed and prof.bathroom_bonus_enabled),
        )
        t_air = (
            air[zk] if (air is not None and zk in air) else prof.comfort_temp_c + 2.0
        )
        out_l[zk] = _live(zk, t_air_c=t_air)
    if demands:
        out_d.update(demands)
    if live:
        out_l.update(live)
    return out_d, out_l


# ============================================================================
# 1. ZoneArbiter — Sum-Types, Path A, Path B, Sink-Gate, P0-8, P1-5a/b/c
# ============================================================================


def test_arbiter_sum_types_global_stop_lockout_manual_off_and_protocol() -> None:
    """Verifies typed `ZoneDemand` handling and clean `ThermalTwinProtocol`."""
    twin = _make_twin()
    assert isinstance(twin, contracts.ThermalTwinProtocol)
    assert not hasattr(contracts.ThermalTwinProtocol, "estimate_harvestable_buffer_wh")
    assert not hasattr(contracts.ThermalTwinProtocol, "predict_cop_ac")

    arbiter = zone_arbiter.ZoneArbiter()
    opts = l2.UserPlannerOptions()

    # GlobalStop closes every zone regardless of wp_cv_planned.
    demands_stop = {zk: l2.GlobalStop(_RC.SUMMER) for zk in zones.CANONICAL_ZONE_KEYS}
    _, live_z = _default_9()
    res_stop = arbiter.arbitrate(
        demands=demands_stop,
        live_zones=live_z,
        twin=twin,
        options=opts,
        system_mode=_MODE.ZOMER,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=18.0,
    )
    assert res_stop.cv_active_for_zones is False
    assert res_stop.forced_wp_run is False
    assert res_stop.estimated_sink_w == 0.0
    assert all(
        not it.valve_open
        and it.kind is _VK.OFF
        and it.reason is _RC.SUMMER
        and it.t_set_display_c is None
        for it in res_stop.zone_intents.values()
    )

    # SensorLockout, NaN air temp, and ManualOff ("Uit is uit") in Path A.
    dem_mix, live_mix = _default_9(
        demands={
            _ZK.BADKAMER: l2.SensorLockout(_RC.SENSOR_STALE),
            _ZK.SLAAPKAMER: l2.ManualOff(),
            _ZK.WERKKAMER_1E: l2.ManualOff(),
        },
        live={
            _ZK.KAMER_1E_MIDDEN: _live(_ZK.KAMER_1E_MIDDEN, t_air_c=math.nan),
        },
        air={_ZK.WK: 18.8, _ZK.WERKKAMER_1E: 8.5},
    )
    res_mix = arbiter.arbitrate(
        demands=dem_mix,
        live_zones=live_mix,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=3.0,
    )
    assert res_mix.zone_intents[_ZK.BADKAMER].kind is _VK.STALE_LOCKOUT
    assert res_mix.zone_intents[_ZK.BADKAMER].valve_open is False
    assert res_mix.zone_intents[_ZK.KAMER_1E_MIDDEN].kind is _VK.STALE_LOCKOUT
    assert res_mix.zone_intents[_ZK.SLAAPKAMER].kind is _VK.OFF
    assert res_mix.zone_intents[_ZK.SLAAPKAMER].reason is _RC.MANUAL_OFF
    assert res_mix.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.OFF
    assert res_mix.zone_intents[_ZK.WERKKAMER_1E].valve_open is False
    assert res_mix.zone_intents[_ZK.WERKKAMER_1E].reason is _RC.MANUAL_OFF
    assert res_mix.zone_intents[_ZK.WERKKAMER_1E].t_set_display_c is None


def test_arbiter_path_a_wk_piggyback_hysteresis_and_bathroom_bonus_away() -> None:
    """Path A: wk EPEX/primary, piggyback Schmitt band, bathroom bonus off in Away."""
    arbiter = zone_arbiter.ZoneArbiter()
    twin = _make_twin()
    opts = l2.UserPlannerOptions()

    # In SLIM: wk warm -> PREHEAT_EPEX, werkkamer_1e bundled -> PREHEAT_BUNDLED,
    # slaapkamer cold -> PIGGYBACK, kantoor cold -> FLOOR_PIGGYBACK,
    # badkamer at 21.0 (< 20.5 + 1.5 - 0.2 = 21.8) -> BATHROOM_BONUS.
    dem, live_z = _default_9(
        demands={
            _ZK.WERKKAMER_1E: _target(
                16.5, t_comfort_day_c=19.5, preheat_bundled_window=True
            ),
        },
        air={
            _ZK.WK: 19.6,
            _ZK.SLAAPKAMER: 17.7,
            _ZK.WERKKAMER_1E: 17.5,
            _ZK.KANTOOR: 19.2,
            _ZK.BADKAMER: 21.0,
        },
    )
    res = arbiter.arbitrate(
        demands=dem,
        live_zones=live_z,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=5.0,
    )
    assert res.cv_active_for_zones is True
    assert res.forced_wp_run is False
    assert res.zone_intents[_ZK.WK].kind is _VK.PREHEAT_EPEX
    assert res.zone_intents[_ZK.WK].reason is _RC.EPEX_CHARGING

    # Without live EPEX prices (kWh goal or EPEX fallback), planned CV on wk is
    # labeled PRIMARY_DEMAND rather than EPEX_CHARGING / PREHEAT_EPEX.
    res_no_epex = arbiter.arbitrate(
        demands=dem,
        live_zones=live_z,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=5.0,
        has_live_epex_prices=False,
    )
    assert res_no_epex.cv_active_for_zones is True
    assert res_no_epex.zone_intents[_ZK.WK].valve_open is True
    assert res_no_epex.zone_intents[_ZK.WK].kind is _VK.PRIMARY_DEMAND
    assert res_no_epex.zone_intents[_ZK.WK].reason is _RC.PRIMARY_DEMAND
    assert res_no_epex.zone_intents[_ZK.WK].hvac_action == "heating"
    assert res.zone_intents[_ZK.SLAAPKAMER].kind is _VK.PIGGYBACK
    assert res.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.PREHEAT_BUNDLED
    assert res.zone_intents[_ZK.WERKKAMER_1E].hvac_action == "preheating"
    assert res.zone_intents[_ZK.KANTOOR].kind is _VK.FLOOR_PIGGYBACK
    assert res.zone_intents[_ZK.BADKAMER].kind is _VK.BATHROOM_BONUS
    assert res.zone_intents[_ZK.BADKAMER].t_set_display_c == 20.5
    assert res.zone_intents[_ZK.BADKAMER].t_set_internal_c == 22.0
    assert twin.sink_calls[-1][2] == zone_arbiter.DEFAULT_V_PRIM_L_MIN
    assert "bg" in twin.sink_calls[-1][1]

    # Piggyback hysteresis: slaapkamer at 18.10 (< 18.0 + 0.15) holds if prev open.
    dem_h, live_h = _default_9(air={_ZK.WK: 19.0, _ZK.SLAAPKAMER: 18.10})
    res_hold = arbiter.arbitrate(
        demands=dem_h,
        live_zones=live_h,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=5.0,
        prev_valve_open={_ZK.SLAAPKAMER: True},
    )
    assert res_hold.zone_intents[_ZK.SLAAPKAMER].valve_open is True
    assert res_hold.zone_intents[_ZK.WK].kind is _VK.PRIMARY_DEMAND

    # In Afwezig (bathroom_bonus_allowed=False), badkamer bonus stays OFF;
    # during VACATION_PREHEAT (bathroom_bonus_allowed=True), bonus returns.
    dem_away, live_away = _default_9(
        bonus_allowed=False,
        demands={
            _ZK.WK: _target(15.5, source=_SRC.AWAY, reason=_RC.AWAY),
            _ZK.BADKAMER: _target(
                15.5,
                source=_SRC.AWAY,
                reason=_RC.AWAY,
                bathroom_bonus_allowed=False,
            ),
        },
        air={_ZK.WK: 15.0, _ZK.BADKAMER: 16.0},
    )
    res_away = arbiter.arbitrate(
        demands=dem_away,
        live_zones=live_away,
        twin=twin,
        options=opts,
        system_mode=_MODE.AFWEZIG,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=0.0,
    )
    assert res_away.zone_intents[_ZK.WK].valve_open is True
    assert res_away.zone_intents[_ZK.BADKAMER].valve_open is False


def test_arbiter_path_b_waiting_3_exceptions_and_3_step_sink_gate() -> None:
    """Path B: WAITING_FOR_PRIMARY, 3 solo exceptions, and 3-step Sink-Gate."""
    arbiter = zone_arbiter.ZoneArbiter()
    opts = l2.UserPlannerOptions()
    twin = _make_twin(
        t_air_wk=19.5,
        t_floor_wk=20.0,
        proxies={
            "gang": 19.0,
            "slaapkamer": 17.5,
            "werkkamer_1e": 17.5,
            "kamer_1e_midden": 17.5,
            "kamer_1e_zuid": 17.5,
            "badkamer": 18.5,
            "badkamer_boven": 18.5,
        },
    )

    # Mild deficit (0.4 °C <= 0.6 °C) -> WAITING_FOR_PRIMARY, no WP start.
    dem_wait, live_wait = _default_9(air={_ZK.WK: 19.6, _ZK.WERKKAMER_1E: 19.6})
    res_wait = arbiter.arbitrate(
        demands=dem_wait,
        live_zones=live_wait,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=7.0,
    )
    assert res_wait.forced_wp_run is False
    assert res_wait.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.WAITING_FOR_PRIMARY
    assert res_wait.zone_intents[_ZK.WERKKAMER_1E].reason is _RC.WAITING_FOR_LIVING_ROOM

    # Step 1 sufficient: 4 cold upper rooms + office piggyback satisfy Q_min alone
    # without needing wk as ANTI_SHORT_CYCLE_SINK.
    dem_s1, live_s1 = _default_9(
        bonus_allowed=False,
        air={
            _ZK.WK: 19.6,
            _ZK.SLAAPKAMER: 17.0,  # deficit 1.0 > 0.6 -> Exception (iii)
            _ZK.WERKKAMER_1E: 19.7,  # waiting
            _ZK.KAMER_1E_MIDDEN: 18.1,  # waiting
            _ZK.KAMER_1E_ZUID: 18.1,  # waiting
            _ZK.KANTOOR: 19.5,  # piggyback_opt
            _ZK.BADKAMER: 19.0,  # deficit 1.5 > 0.6
        },
    )
    res_s1 = arbiter.arbitrate(
        demands=dem_s1,
        live_zones=live_s1,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=-2.0,  # Lower T-CAP Q_min -> Step 1 upper bundle suffices
    )
    assert res_s1.forced_wp_run is True
    assert res_s1.zone_intents[_ZK.SLAAPKAMER].valve_open is True
    assert res_s1.zone_intents[_ZK.WK].valve_open is False

    # Step 3: single small urgent room (preheat_urgent=True, Exception i) needs
    # wk as ANTI_SHORT_CYCLE_SINK to clear Q_min.
    dem_s3, live_s3 = _default_9(
        demands={
            _ZK.WERKKAMER_1E: _target(16.5, t_comfort_day_c=20.0, preheat_urgent=True),
        },
        air={_ZK.WK: 19.5, _ZK.WERKKAMER_1E: 17.5, _ZK.BADKAMER: 22.5},
    )
    res_s3 = arbiter.arbitrate(
        demands=dem_s3,
        live_zones=live_s3,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_s3.forced_wp_run is True
    assert res_s3.forced_t_sup_c is not None
    assert 26 <= res_s3.forced_t_sup_c <= 28
    assert res_s3.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.PREHEAT_URGENT
    assert res_s3.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_s3.zone_intents[_ZK.WK].valve_open is True

    # Step 2 (bonus bathroom) + Exception (ii) boost: when wk is at air ceiling
    # (>= 19.5 + 1.30 = 20.8 °C), boost room cannot pull wk -> DEFERRED_NO_SINK
    # if upper rooms + bonus don't reach Q_min.
    dem_def, live_def = _default_9(
        demands={
            _ZK.WERKKAMER_1E: _target(20.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE),
        },
        air={_ZK.WK: 21.0, _ZK.WERKKAMER_1E: 18.0, _ZK.BADKAMER: 22.5},
    )
    res_def = arbiter.arbitrate(
        demands=dem_def,
        live_zones=live_def,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=10.0,
    )
    assert res_def.forced_wp_run is False
    assert res_def.zone_intents[_ZK.WK].valve_open is False
    assert res_def.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.DEFERRED_NO_SINK
    assert res_def.zone_intents[_ZK.WERKKAMER_1E].reason is _RC.WAITING_FOR_SINK


def test_arbiter_p0_8_frost_guard_never_deferred_by_sink_gate() -> None:
    """Fix P0-8: Active/Away < 15 °C FROST_GUARD bypasses Sink-Gate; ManualOff OFF."""
    arbiter = zone_arbiter.ZoneArbiter()
    opts = l2.UserPlannerOptions()
    # wk above BOTH air ceiling (25.0 °C) and PVC surface ceiling (~27.1 °C).
    twin = _make_twin(t_air_wk=25.0, t_floor_wk=28.0, proxies={"werkkamer_1e": 16.0})

    # Case 1 ("Uit is uit"): ManualOff stays OFF even at < 10 °C (9.2 °C).
    dem_m, live_m = _default_9(
        bonus_allowed=False,
        demands={_ZK.WERKKAMER_1E: l2.ManualOff()},
        air={_ZK.WK: 25.0, _ZK.WERKKAMER_1E: 9.2},
    )
    res_m = arbiter.arbitrate(
        demands=dem_m,
        live_zones=live_m,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=10.0,
    )
    assert res_m.forced_wp_run is False
    assert res_m.cv_active_for_zones is False
    assert res_m.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.OFF
    assert res_m.zone_intents[_ZK.WERKKAMER_1E].valve_open is False
    assert res_m.zone_intents[_ZK.WERKKAMER_1E].reason is _RC.MANUAL_OFF

    # Case 2: ActiveTarget emergency (< 15 °C) NEVER deferred by Sink-Gate (P0-8).
    dem_e, live_e = _default_9(
        bonus_allowed=False,
        air={_ZK.WK: 25.0, _ZK.LOGEERKAMER: 14.3},
    )
    res_e = arbiter.arbitrate(
        demands=dem_e,
        live_zones=live_e,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=10.0,
    )
    assert res_e.forced_wp_run is True
    assert res_e.cv_active_for_zones is True
    assert res_e.forced_t_sup_c == zone_arbiter.ANTI_PENDEL_T_SUP_MAX_C
    assert res_e.zone_intents[_ZK.LOGEERKAMER].kind is _VK.FROST_GUARD
    assert res_e.zone_intents[_ZK.LOGEERKAMER].valve_open is True
    assert res_e.zone_intents[_ZK.WK].valve_open is False


def test_arbiter_p1_5a_path_a_piggyback_never_hijacks_path_b_solo_hysteresis() -> None:
    """Fix P1-5a: `solo_active_zones_from_result` is all-False after Path A."""
    arbiter = zone_arbiter.ZoneArbiter()
    twin = _make_twin()
    opts = l2.UserPlannerOptions()

    # Tick 1 (Path A): slaapkamer opens as PIGGYBACK with mild 0.3 °C deficit.
    dem, live_z = _default_9(air={_ZK.WK: 19.0, _ZK.SLAAPKAMER: 17.7})
    res_a = arbiter.arbitrate(
        demands=dem,
        live_zones=live_z,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=5.0,
    )
    assert res_a.zone_intents[_ZK.SLAAPKAMER].valve_open is True
    solo_after_a = zone_arbiter.solo_active_zones_from_result(res_a)
    assert all(v is False for v in solo_after_a.values())

    # Tick 2 (Path B): feeding solo_after_a must NOT latch Exception (iii)!
    res_b = arbiter.arbitrate(
        demands=dem,
        live_zones=live_z,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=5.0,
        was_solo_active=solo_after_a,
    )
    assert res_b.forced_wp_run is False
    assert res_b.zone_intents[_ZK.SLAAPKAMER].kind is _VK.WAITING_FOR_PRIMARY

    # Genuine Path-B solo run (> 0.6 °C deficit) marks slaapkamer True, excludes
    # ANTI_SHORT_CYCLE_SINK wk, and holds slaapkamer open at 17.7 °C on next tick.
    dem_cold, live_cold = _default_9(air={_ZK.WK: 19.5, _ZK.SLAAPKAMER: 17.0})
    res_b_solo = arbiter.arbitrate(
        demands=dem_cold,
        live_zones=live_cold,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=5.0,
    )
    assert res_b_solo.forced_wp_run is True
    solo_after_b = zone_arbiter.solo_active_zones_from_result(res_b_solo)
    assert solo_after_b[_ZK.SLAAPKAMER] is True
    assert solo_after_b[_ZK.WK] is False

    res_b_hold = arbiter.arbitrate(
        demands=dem,
        live_zones=live_z,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=5.0,
        was_solo_active=solo_after_b,
    )
    assert res_b_hold.forced_wp_run is True
    assert res_b_hold.zone_intents[_ZK.SLAAPKAMER].valve_open is True


def test_arbiter_p1_5b_wk_boost_and_p1_5c_dhw_active_blocks_path_b() -> None:
    """M2 (`wk` boost owned by BlockEvaluator, FROST_GUARD sacred) & P1-5c (DHW)."""
    arbiter = zone_arbiter.ZoneArbiter()
    twin = _make_twin(t_air_wk=19.0, t_floor_wk=20.0)
    opts = l2.UserPlannerOptions()

    # M2 single authority: wk boost opens via Path A when BlockEvaluator planned CV,
    # and does NOT bypass BlockEvaluator via Path B when wp_cv_planned=False.
    dem_boost, live_boost = _default_9(
        demands={
            _ZK.WK: _target(21.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE),
        },
        air={_ZK.WK: 19.5},
    )
    res_boost_a = arbiter.arbitrate(
        demands=dem_boost,
        live_zones=live_boost,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=30,
        t_out_c=5.0,
    )
    assert res_boost_a.cv_active_for_zones is True
    assert res_boost_a.forced_wp_run is False
    assert res_boost_a.zone_intents[_ZK.WK].kind is _VK.PRIMARY_DEMAND
    assert res_boost_a.zone_intents[_ZK.WK].reason is _RC.BOOST_ACTIVE
    assert res_boost_a.zone_intents[_ZK.WK].valve_open is True

    res_boost_b = arbiter.arbitrate(
        demands=dem_boost,
        live_zones=live_boost,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=5.0,
    )
    assert res_boost_b.forced_wp_run is False
    assert res_boost_b.cv_active_for_zones is False
    assert res_boost_b.zone_intents[_ZK.WK].valve_open is False

    # FROST_GUARD (< 15.0 °C) on wk still forces Path B safely!
    dem_frost, live_frost = _default_9(
        demands={
            _ZK.WK: _target(19.5, source=_SRC.SCHEDULE_ACTIVE),
        },
        air={_ZK.WK: 14.5},
    )
    res_frost = arbiter.arbitrate(
        demands=dem_frost,
        live_zones=live_frost,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=5.0,
    )
    assert res_frost.forced_wp_run is True
    assert res_frost.zone_intents[_ZK.WK].kind is _VK.FROST_GUARD
    assert res_frost.zone_intents[_ZK.WK].valve_open is True

    # P1-5c: dhw_active_now=True blocks Path B (even boost + < 15 °C emergency!).
    dem_dhw, live_dhw = _default_9(
        demands={
            _ZK.WK: _target(21.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE),
            _ZK.WERKKAMER_1E: l2.ManualOff(),
        },
        air={
            _ZK.WK: 19.0,
            _ZK.WERKKAMER_1E: 9.0,
            _ZK.LOGEERKAMER: 14.0,
            _ZK.SLAAPKAMER: 21.0,
        },
    )
    res_dhw = arbiter.arbitrate(
        demands=dem_dhw,
        live_zones=live_dhw,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=5.0,
        dhw_active_now=True,
    )
    assert res_dhw.forced_wp_run is False
    assert res_dhw.cv_active_for_zones is False
    assert res_dhw.estimated_sink_w == 0.0
    assert all(not it.valve_open for it in res_dhw.zone_intents.values())
    assert res_dhw.zone_intents[_ZK.WK].kind is _VK.WAITING_FOR_PRIMARY
    assert res_dhw.zone_intents[_ZK.WK].reason is _RC.DHW_ACTIVE
    assert res_dhw.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.OFF
    assert res_dhw.zone_intents[_ZK.WERKKAMER_1E].reason is _RC.MANUAL_OFF
    assert res_dhw.zone_intents[_ZK.LOGEERKAMER].kind is _VK.WAITING_FOR_PRIMARY
    assert res_dhw.zone_intents[_ZK.LOGEERKAMER].reason is _RC.DHW_ACTIVE
    assert res_dhw.zone_intents[_ZK.SLAAPKAMER].kind is _VK.OFF
    assert res_dhw.zone_intents[_ZK.SLAAPKAMER].reason is _RC.ON_TARGET


def test_arbiter_k3_wk_blocked_skips_path_a_and_enforces_sink_gate() -> None:
    """K3: `wk` ManualOff/SensorLockout skips Path A even when `wp_cv_planned=True`."""
    arbiter = zone_arbiter.ZoneArbiter()
    twin = _make_twin(t_air_wk=18.0, t_floor_wk=19.5)
    opts = l2.UserPlannerOptions()

    for wk_demand, expected_kind, expected_reason in (
        (l2.ManualOff(), _VK.OFF, _RC.MANUAL_OFF),
        (l2.SensorLockout(_RC.SENSOR_STALE), _VK.STALE_LOCKOUT, _RC.SENSOR_STALE),
    ):
        dem, live_z = _default_9(
            bonus_allowed=False,
            demands={_ZK.WK: wk_demand},
            air={
                _ZK.WK: 18.0,
                _ZK.BADKAMER: 19.0,  # urgent deficit 1.5 °C (> 0.6), ~540 W sink alone
            },
        )
        res = arbiter.arbitrate(
            demands=dem,
            live_zones=live_z,
            twin=twin,
            options=opts,
            system_mode=_MODE.SLIM,
            wp_cv_planned=True,
            planned_t_sup_c=30,
            t_out_c=5.0,
        )
        assert res.forced_wp_run is False
        assert res.cv_active_for_zones is False
        assert res.zone_intents[_ZK.WK].kind is expected_kind
        assert res.zone_intents[_ZK.WK].reason is expected_reason
        assert res.zone_intents[_ZK.WK].valve_open is False
        assert res.zone_intents[_ZK.BADKAMER].kind is _VK.DEFERRED_NO_SINK
        assert res.zone_intents[_ZK.BADKAMER].reason is _RC.WAITING_FOR_SINK
        assert res.zone_intents[_ZK.BADKAMER].valve_open is False


# ============================================================================
# 2. HybridOfficeController — 4 States, Floor-Only Piggyback, P1-4a/b/c/d, Guards
# ============================================================================


def test_office_4_states_strict_floor_only_piggyback() -> None:
    """Strict floor-only FLOOR_PIGGYBACK: AC stays OFF even on cold deficit > 0.6 °C."""
    assert tuple(_OM) == (
        _OM.OFF,
        _OM.AC_PREHEAT,
        _OM.AC_MAINTAIN,
        _OM.FLOOR_PIGGYBACK,
    )

    ctrl = hybrid_office.HybridOfficeController()
    now = _utc_ts(2026, 1, 15, 9, 0)
    dem = _target(20.0, source=_SRC.SCHEDULE_ACTIVE)

    # Mild deficit (0.4 °C): floor open, AC stays OFF.
    i_mild = ctrl.evaluate(
        now_utc=now,
        kt_demand=dem,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.6),
        floor_heat_available=True,
    )
    assert i_mild.mode is _OM.FLOOR_PIGGYBACK
    assert i_mild.request_floor_valve is True
    assert i_mild.hvac_mode == "off"
    assert i_mild.target_temp_c is None
    assert i_mild.reason is _RC.OFFICE_FLOOR_PIGGYBACK

    # Large deficit (0.8 °C > 0.6 °C): STILL strict floor-only (no combined floor+AC!).
    i_cold = ctrl.evaluate(
        now_utc=now + 60,
        kt_demand=dem,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.2, valve_open=True),
        floor_heat_available=True,
        prev_intent=i_mild,
    )
    assert i_cold.mode is _OM.FLOOR_PIGGYBACK
    assert i_cold.request_floor_valve is True
    assert i_cold.hvac_mode == "off"
    assert i_cold.target_temp_c is None
    assert i_cold.reason is _RC.OFFICE_FLOOR_PIGGYBACK

    # Reaches t_set (20.05 °C): floor holds in +0.15 °C hysteresis band, AC stays OFF.
    i_done = ctrl.evaluate(
        now_utc=now + 180,
        kt_demand=dem,
        live_state=_live(_ZK.KANTOOR, t_air_c=20.05, valve_open=True),
        floor_heat_available=True,
        prev_intent=i_cold,
    )
    assert i_done.mode is _OM.FLOOR_PIGGYBACK
    assert i_done.hvac_mode == "off"
    assert i_done.request_floor_valve is True

    # Above t_set + 0.15 (20.20 °C): exits cleanly to OFF.
    i_off = ctrl.evaluate(
        now_utc=now + 240,
        kt_demand=dem,
        live_state=_live(_ZK.KANTOOR, t_air_c=20.20, valve_open=True),
        floor_heat_available=True,
        prev_intent=i_done,
    )
    assert i_off.mode is _OM.OFF
    assert i_off.request_floor_valve is False
    assert i_off.hvac_mode == "off"


def test_office_p1_4a_b_c_d_preheat_lead_time_order_and_vacation() -> None:
    """Fixes P1-4a (dt_s=900, q_fh_max_w=0), P1-4b (Arbiter order), P1-4c, P1-4d."""
    # P1-4b: ZoneArbiter.arbitrate does not accept or mutate OfficeAcIntent.
    sig = inspect.signature(zone_arbiter.ZoneArbiter.arbitrate)
    assert "office_ac_intent" not in sig.parameters

    # P1-4a: lead time calls twin with dt_s=900.0, q_fh_max_w=0.0, max_surface=27.0.
    twin = _make_twin(t_air_kt=16.0, t_floor_kt=16.5)
    exog_kt = [
        contracts.ExogenousStepInput(t_out_c=2.0, t_down_c=18.5, t_up_c=0.0)
        for _ in range(12)
    ]
    lead = hybrid_office.estimate_office_ac_preheat_lead_time_min(
        twin=twin, t_air_c=16.0, target_temp_c=20.0, exog_kt=exog_kt
    )
    assert 10 <= lead <= 60
    assert len(twin.preheat_calls) == 1
    assert twin.preheat_calls[0]["zone"] == "kt"
    assert twin.preheat_calls[0]["dt_s"] == 900.0
    assert twin.preheat_calls[0]["q_fh_max_w"] == 0.0
    assert twin.preheat_calls[0]["p_el_ac_w"] == 900.0
    assert twin.preheat_calls[0]["max_surface_temp_c"] == 27.0

    # Fallback heuristic without twin/exog and 0 min when already warm.
    assert (
        hybrid_office.estimate_office_ac_preheat_lead_time_min(
            twin=None, t_air_c=18.0, target_temp_c=20.0
        )
        == 35
    )
    assert (
        hybrid_office.estimate_office_ac_preheat_lead_time_min(
            twin=twin, t_air_c=20.5, target_temp_c=20.0, exog_kt=exog_kt
        )
        == 0
    )

    # Pre-workday SCHEDULE_INACTIVE enters AC_PREHEAT on "medium"; P1-4c reflects
    # floor_heat_available in request_floor_valve.
    ctrl = hybrid_office.HybridOfficeController()
    now = _utc_ts(2026, 1, 19, 7, 30)
    dem_inact = _target(
        16.0,
        t_comfort_day_c=20.0,
        source=_SRC.SCHEDULE_INACTIVE,
        reason=_RC.SCHEDULE_INACTIVE,
    )
    i_pre = ctrl.evaluate(
        now_utc=now,
        kt_demand=dem_inact,
        live_state=_live(_ZK.KANTOOR, t_air_c=16.5),
        floor_heat_available=True,
        twin=twin,
        exog_kt=exog_kt,
        next_active_start_utc=now + 15 * 60,
    )
    assert i_pre.mode is _OM.AC_PREHEAT
    assert i_pre.hvac_mode == "heat"
    assert i_pre.fan_mode == "medium"
    assert i_pre.target_temp_c == 20.0
    assert i_pre.request_floor_valve is True  # P1-4c

    # P1-4c: With floor_heat_available=False, active comfort uses AC_MAINTAIN
    # with fan hysteresis (>0.50 -> low, <=0.30 -> quiet).
    dem_act = _target(20.0, source=_SRC.SCHEDULE_ACTIVE)
    i_low = ctrl.evaluate(
        now_utc=now + 900,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.3),
        floor_heat_available=False,
    )
    assert i_low.mode is _OM.AC_MAINTAIN
    assert i_low.fan_mode == "low"
    assert i_low.request_floor_valve is False
    i_dead = ctrl.evaluate(
        now_utc=now + 960,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.6),
        floor_heat_available=False,
        prev_intent=i_low,
    )
    assert i_dead.fan_mode == "low"  # Deadband holds "low"
    i_quiet = ctrl.evaluate(
        now_utc=now + 1020,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.8),
        floor_heat_available=False,
        prev_intent=i_dead,
    )
    assert i_quiet.fan_mode == "quiet"

    # P1-4d: VACATION_PREHEAT (and cold BOOST) trigger AC_PREHEAT on "medium".
    dem_vac = _target(
        20.0,
        source=_SRC.VACATION_PREHEAT,
        reason=_RC.VACATION_PREHEAT,
    )
    i_vac = ctrl.evaluate(
        now_utc=now,
        kt_demand=dem_vac,
        live_state=_live(_ZK.KANTOOR, t_air_c=15.5),
        floor_heat_available=False,
    )
    assert i_vac.mode is _OM.AC_PREHEAT
    assert i_vac.hvac_mode == "heat"
    assert i_vac.fan_mode == "medium"
    assert i_vac.reason is _RC.OFFICE_AC_PREHEAT


def test_office_mhi_override_defrost_and_away_frost_fallback() -> None:
    """Tests MHI override + silent floor, ac_defrosting freeze, and Away -10 °C."""
    ctrl = hybrid_office.HybridOfficeController()
    now = _utc_ts(2026, 1, 15, 11, 0)
    dem_act = _target(20.0, source=_SRC.SCHEDULE_ACTIVE)

    # MHI override with floor available -> silent FLOOR_PIGGYBACK, no AC commands.
    i_ov = ctrl.evaluate(
        now_utc=now,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=18.5),
        floor_heat_available=True,
        mhi_override_active=True,
    )
    assert i_ov.mode is _OM.FLOOR_PIGGYBACK
    assert i_ov.request_floor_valve is True
    assert i_ov.send_command is False
    assert i_ov.override_respected is True
    assert i_ov.reason is _RC.OFFICE_OVERRIDE

    # ac_defrosting=True freezes AC commands cleanly without clearing prev state.
    prev_ac = l2.OfficeAcIntent(
        mode=_OM.AC_MAINTAIN,
        hvac_mode="heat",
        target_temp_c=20.0,
        fan_mode="low",
        swing_mode="lowest",
        request_floor_valve=False,
        send_command=True,
        override_respected=False,
        reason=_RC.OFFICE_AC_MAINTAIN,
    )
    i_def = ctrl.evaluate(
        now_utc=now + 60,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.0),
        floor_heat_available=False,
        ac_defrosting=True,
        prev_intent=prev_ac,
    )
    assert i_def.send_command is False
    assert i_def.reason is _RC.OFFICE_AC_DEFROST
    assert i_def.hvac_mode == "heat"
    assert i_def.fan_mode == "low"

    # Away at -10 °C outdoor (attic drops to 14.6 °C < 15.0 °C):
    # (a) AC available -> quiet AC_MAINTAIN frost guard until 15.5 °C exit.
    dem_away = _target(15.5, source=_SRC.AWAY, reason=_RC.AWAY)
    i_fr_ac = ctrl.evaluate(
        now_utc=now,
        kt_demand=dem_away,
        live_state=_live(_ZK.KANTOOR, t_air_c=14.6),
        floor_heat_available=False,
        ac_available=True,
    )
    assert i_fr_ac.mode is _OM.AC_MAINTAIN
    assert i_fr_ac.hvac_mode == "heat"
    assert i_fr_ac.fan_mode == "quiet"
    assert i_fr_ac.target_temp_c == 15.5

    # Also holds hard 15.0 °C frost floor via AC_MAINTAIN even when floor runs.
    i_fr_ac_fl = ctrl.evaluate(
        now_utc=now,
        kt_demand=dem_away,
        live_state=_live(_ZK.KANTOOR, t_air_c=14.6),
        floor_heat_available=True,
        ac_available=True,
    )
    assert i_fr_ac_fl.mode is _OM.AC_MAINTAIN
    assert i_fr_ac_fl.hvac_mode == "heat"
    assert i_fr_ac_fl.fan_mode == "quiet"
    assert i_fr_ac_fl.request_floor_valve is False

    # (b) AC unavailable -> floor frost fallback (`FROST_GUARD`) + Arbiter opens kt.
    i_fr_fl = ctrl.evaluate(
        now_utc=now,
        kt_demand=dem_away,
        live_state=_live(_ZK.KANTOOR, t_air_c=14.6),
        floor_heat_available=False,
        ac_available=False,
    )
    assert i_fr_fl.mode is _OM.OFF
    assert i_fr_fl.request_floor_valve is True
    assert i_fr_fl.send_command is False
    assert i_fr_fl.reason is _RC.FROST_GUARD

    # GlobalStop / SensorLockout / ManualOff ("Uit is uit") safety handling.
    assert (
        ctrl.evaluate(
            now_utc=now,
            kt_demand=l2.GlobalStop(_RC.SUMMER),
            live_state=_live(_ZK.KANTOOR, t_air_c=22.0),
            floor_heat_available=False,
        ).mode
        is _OM.OFF
    )
    i_mf = ctrl.evaluate(
        now_utc=now,
        kt_demand=l2.ManualOff(),
        live_state=_live(_ZK.KANTOOR, t_air_c=9.0),
        floor_heat_available=False,
    )
    assert i_mf.mode is _OM.OFF
    assert i_mf.request_floor_valve is False
    assert i_mf.hvac_mode == "off"
    assert i_mf.send_command is True
    assert i_mf.reason is _RC.MANUAL_OFF


def test_zone_arbiter_and_office_ast_pure_python_boundaries() -> None:
    """Verifies zero HA/NumPy/SciPy/`engine`/`priors` imports in both modules."""
    domain_dir = (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "betonbatterij"
        / "domain"
    )
    forbidden = {"homeassistant", "numpy", "scipy", "engine", "priors"}
    for fname in ("zone_arbiter.py", "hybrid_office.py"):
        tree = ast.parse((domain_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                names = {a.name for a in node.names}
                assert parts.isdisjoint(forbidden)
                assert names.isdisjoint({"engine", "priors"})


# ============================================================================
# 3. Group 1 Regressions: H11, H12, H13, MhiAcGuard, KPI Backward NTP
# ============================================================================


def test_h11_preheat_urgent_holds_schmitt_band_without_cold_start() -> None:
    """H11: `preheat_urgent` stays True in `[t_day-0.15, t_day+0.15)`."""
    opts = l2.UserPlannerOptions()
    prof_wk1 = dataclasses.replace(
        opts.zone_profiles[_ZK.WERKKAMER_1E], comfort_temp_c=19.0
    )
    opts_wk1 = dataclasses.replace(
        opts, zone_profiles={**opts.zone_profiles, _ZK.WERKKAMER_1E: prof_wk1}
    )
    wk1_sched = l2.WeeklySchedule(
        days={d: (l2.TimeBlock(540, 1020),) for d in range(7)}
    )
    schedules = {prof_wk1.schedule_entity_id: wk1_sched}
    ts_0830 = time_utils.local_wall_to_utc(2026, 2, 10, 8, 30)
    mode = l2.EffectiveModeSnapshot(
        configured_mode=_MODE.SLIM,
        effective_mode=_MODE.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=_RC.EPEX_CHARGING,
    )

    def _wk1_demand(t_air: float) -> l2.ActiveTarget:
        ctx = schedule_projection.ScheduleContext(
            now_utc=ts_0830,
            mode=mode,
            options=opts_wk1,
            live_states={_ZK.WERKKAMER_1E: _live(_ZK.WERKKAMER_1E, t_air_c=t_air)},
            schedules_by_entity=schedules,
        )
        dem = schedule_projection.resolve_zone_demand(ctx, _ZK.WERKKAMER_1E)
        assert isinstance(dem, l2.ActiveTarget)
        return dem

    # Inside upper Schmitt band [18.85, 19.15): urgent=True so arbiter owns hysteresis.
    dem_band = _wk1_demand(18.9)
    assert dem_band.preheat_urgent is True
    # Above upper Schmitt ceiling (>= 19.15): urgent=False.
    assert _wk1_demand(19.2).preheat_urgent is False

    arbiter = zone_arbiter.ZoneArbiter()
    twin = _make_twin(t_air_wk=19.5, t_floor_wk=20.0)
    dem_map, live_map = _default_9(
        demands={_ZK.WERKKAMER_1E: dem_band},
        air={_ZK.WK: 19.5, _ZK.WERKKAMER_1E: 18.9},
    )
    # Cold start at 18.9 °C (>= 18.85) does NOT start solo run.
    res_cold = arbiter.arbitrate(
        demands=dem_map,
        live_zones=live_map,
        twin=twin,
        options=opts_wk1,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
        was_solo_active={_ZK.WERKKAMER_1E: False},
    )
    assert res_cold.forced_wp_run is False

    # Already-active solo preheat holds smoothly through 18.9 °C without chattering.
    res_hold = arbiter.arbitrate(
        demands=dem_map,
        live_zones=live_map,
        twin=twin,
        options=opts_wk1,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
        was_solo_active={_ZK.WERKKAMER_1E: True},
    )
    assert res_hold.forced_wp_run is True
    assert res_hold.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.PREHEAT_URGENT


def test_h12_manual_summer_exit_cooldown_preserved_across_afwezig() -> None:
    """H12: `Slim -> Afwezig -> Slim` preserves `manual_summer_exit_utc` cooldown."""
    opts = l2.UserPlannerOptions()
    t0 = _utc_ts(2026, 5, 22, 12, 0)
    warm_ring = tuple((t0 - (199 - i) * 900, 17.5) for i in range(200))
    st_zomer = l2.ModeState(
        system_mode=_MODE.ZOMER,
        t_out_72h_ring=warm_ring,
    )

    st_slim, exit_ts = mode_controller.apply_manual_mode_selection(
        st_zomer, _MODE.SLIM, t0
    )
    assert exit_ts == t0
    assert st_slim.manual_summer_exit_utc == t0

    st_away, away_exit_ts = mode_controller.apply_manual_mode_selection(
        st_slim, _MODE.AFWEZIG, t0 + 600
    )
    assert st_away.system_mode is _MODE.AFWEZIG
    assert st_away.manual_summer_exit_utc == t0
    assert away_exit_ts == t0

    st_back, back_exit_ts = mode_controller.apply_manual_mode_selection(
        st_away, _MODE.SLIM, t0 + 1200
    )
    assert st_back.system_mode is _MODE.SLIM
    assert st_back.manual_summer_exit_utc == t0
    assert back_exit_ts == t0

    # Evaluating on warm 72h ring stays in SLIM due to preserved 24h cooldown.
    t_check = t0 + 3600
    ring_now = mode_controller.update_t_out_72h_ring(warm_ring, t_check, 17.8)
    step_res = mode_controller.evaluate_mode_step(
        dataclasses.replace(st_back, t_out_72h_ring=ring_now),
        opts,
        wp_cooling_active=False,
        t_air_wk_c=20.0,
        t_set_wk_c=19.5,
        now_utc=t_check,
    )
    assert step_res.mode_state.system_mode is _MODE.SLIM
    assert step_res.manual_summer_exit_utc == t0
    assert step_res.reason == "manual_exit_cooldown"


def test_h13_wk_vacation_lead_short_unreachable_horizon_uses_unmodeled_fallback() -> (
    None
):
    """H13: Unreachable short horizon uses `unmodeled_fallback_min`, not 90 min."""

    class _ShortUnreachableTwin:
        def estimate_preheat_lead_time(self, **_: Any) -> contracts.PreheatEstimate:
            return contracts.PreheatEstimate(
                reachable=False,
                lead_time_min=60.0,
                predicted_t_air_end_c=16.2,
                predicted_t_floor_end_c=17.5,
                total_thermal_energy_kwh=1.5,
            )

    t_now = _utc_ts(2026, 2, 10, 6, 0)
    opts = l2.UserPlannerOptions()
    ctx = schedule_projection.ScheduleContext(
        now_utc=t_now,
        mode=l2.EffectiveModeSnapshot(
            configured_mode=_MODE.AFWEZIG,
            effective_mode=_MODE.AFWEZIG,
            cooling_active=False,
            manual_summer_lock=False,
            reason=_RC.AWAY,
        ),
        options=opts,
        live_states={_ZK.WK: _live(_ZK.WK, t_air_c=15.5)},
        vacation_return_utc=t_now + 12 * 3600,
        twin=_ShortUnreachableTwin(),  # type: ignore[arg-type]
        exog_wk=tuple(contracts.ExogenousStepInput(t_out_c=0.0) for _ in range(4)),
    )
    lead_min = schedule_projection.compute_wk_vacation_lead_min(ctx)
    assert lead_min == 360


def test_mhi_ac_guard_none_readings_clear_rollback_and_reacquire_send_command() -> None:
    """MhiAcGuard: None temp/fan, clear_override rollback, and send_command."""
    guard = mhi_ac_guard.MhiAcGuard()
    t0 = _utc_ts(2026, 1, 15, 10, 0)
    it_heat = l2.OfficeAcIntent(
        mode=_OM.AC_MAINTAIN,
        hvac_mode="heat",
        target_temp_c=20.0,
        fan_mode="low",
        swing_mode="lowest",
        request_floor_valve=False,
        send_command=True,
        override_respected=False,
        reason=_RC.OFFICE_AC_MAINTAIN,
    )

    def _make_tel(
        ts_utc: int,
        *,
        ac_hvac_mode: str = "heat",
        ac_target_temp_c: float | None = 20.0,
        ac_fan_mode: str | None = "low",
    ) -> l2.ExecutionTelemetry:
        return l2.ExecutionTelemetry(
            ts_utc=ts_utc,
            heishamon_online=True,
            wp_heating_mode="direct",
            wp_compressor_freq_hz=0.0,
            wp_outlet_temp_c=23.0,
            wp_inlet_temp_c=22.5,
            wp_z1_hvac_mode="off",
            wp_z1_target_temp_c=27,
            wp_operating_mode="Heat only",
            wp_defrosting=False,
            wp_cooling_active=False,
            t_buf_top_raw_c=23.0,
            t_buf_bot_raw_c=22.5,
            dhw=l2.DhwLiveState(
                t_top_c=48.0,
                t_bot_c=44.0,
                t_ntc_c=47.0,
                top_fresh=True,
                ntc_fresh=True,
                threeway_valve="Room",
                heishamon_dhw_target_c=52.0,
                sonoff_heater_on=False,
                wp_internal_heater_on=False,
                sonoff_power_w=0.0,
            ),
            ec_pump_on=False,
            valve_open_by_zone={zk: False for zk in l2.CANONICAL_ZONE_KEYS},
            offline_manifolds=frozenset(),
            t_air_by_zone={zk: 19.0 for zk in l2.CANONICAL_ZONE_KEYS},
            t_surface_wk_c=21.0,
            t_floor_wk_c=21.5,
            t_floor_kt_c=18.5,
            t_floor_proxies_c={},
            ac_hvac_mode=ac_hvac_mode,
            ac_target_temp_c=ac_target_temp_c,
            ac_fan_mode=ac_fan_mode,
            ac_swing_mode="lowest",
        )

    tel_heat = _make_tel(t0)
    res_boot = guard.step(it_heat, tel_heat, t0, 0.0)
    assert res_boot.override_active is False

    # 1. Transient ESPHome reconnect (None temp or fan) must NOT latch override.
    res_none_temp = guard.step(
        it_heat,
        dataclasses.replace(tel_heat, ts_utc=t0 + 60, ac_target_temp_c=None),
        t0 + 60,
        60.0,
    )
    assert res_none_temp.override_active is False
    res_none_fan = guard.step(
        it_heat,
        dataclasses.replace(tel_heat, ts_utc=t0 + 120, ac_fan_mode=None),
        t0 + 120,
        120.0,
    )
    assert res_none_fan.override_active is False

    # 2. clear_override() drops rollback snapshot so failed rollback cannot undo it.
    g_clr = mhi_ac_guard.MhiAcGuard()
    r_send = g_clr.step(
        it_heat,
        _make_tel(t0, ac_hvac_mode="off", ac_target_temp_c=None, ac_fan_mode=None),
        t0,
        0.0,
    )
    assert r_send.command is not None
    g_clr.clear_override()
    g_clr.rollback_failed_command()
    assert g_clr.last_sent_cmd is None
    assert g_clr.override_until_utc is None

    # 3. _reacquire_pending respects send_command=False unless clear_override=True.
    it_off_nosend = l2.OfficeAcIntent(
        mode=_OM.OFF,
        hvac_mode="off",
        target_temp_c=None,
        fan_mode=None,
        swing_mode=None,
        request_floor_valve=False,
        send_command=False,
        override_respected=False,
        reason=_RC.OFFICE_OVERRIDE,
    )
    g_reacq = mhi_ac_guard.MhiAcGuard()
    g_reacq.restore_override(t0 + 60)
    r_exp = g_reacq.step(
        it_off_nosend,
        dataclasses.replace(tel_heat, ts_utc=t0 + 60),
        t0 + 60,
        60.0,
    )
    assert r_exp.override_active is False
    assert r_exp.command is None

    # Explicit clear_override=True still emits OFF even when send_command=False.
    g_reacq.restore_override(t0 + 3600)
    r_explicit = g_reacq.step(
        it_off_nosend,
        dataclasses.replace(tel_heat, ts_utc=t0 + 120),
        t0 + 120,
        120.0,
        clear_override=True,
    )
    assert r_explicit.override_active is False
    assert r_explicit.command == l2.MhiAcCommand(hvac_mode="off")


def test_kpi_tracker_ignores_backward_ntp_jump_across_midnight() -> None:
    """KPI tracker: backward NTP jump across midnight preserves `history_7d`."""
    t_day1 = time_utils.local_wall_to_utc(2026, 1, 15, 12, 0)
    t_day2_start = time_utils.local_wall_to_utc(2026, 1, 16, 0, 0) + 10
    t_ntp_back = time_utils.local_wall_to_utc(2026, 1, 15, 23, 59) + 50
    t_day2_next = t_day2_start + 40

    st = l2.KpiState()
    st = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day1,
        dt_s=900.0,
        p_kaal_eur_kwh=0.10,
        wp_power_el_w=1000.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=10,
    )
    st = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day1 + 900,
        dt_s=900.0,
        p_kaal_eur_kwh=0.10,
        wp_power_el_w=1000.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=13,  # +3 starts on Day 1
    )
    st_day2 = kpi_tracker.update_kpi_state(
        st,
        now_utc=t_day2_start,
        dt_s=60.0,
        p_kaal_eur_kwh=0.15,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=13,
    )
    assert len(st_day2.history_7d) == 1
    assert st_day2.history_7d[0].day_local == "2026-01-15"
    assert st_day2.history_7d[0].starts_today == 3

    # Backward NTP jump (00:00:10 -> 23:59:50) followed by forward tick (00:00:50).
    st_back = kpi_tracker.update_kpi_state(
        st_day2,
        now_utc=t_ntp_back,
        dt_s=60.0,
        p_kaal_eur_kwh=0.15,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=13,
    )
    assert st_back.today.day_local == "2026-01-16"
    assert len(st_back.history_7d) == 1
    assert st_back.history_7d[0].starts_today == 3

    st_recovered = kpi_tracker.update_kpi_state(
        st_back,
        now_utc=t_day2_next,
        dt_s=60.0,
        p_kaal_eur_kwh=0.15,
        wp_power_el_w=0.0,
        ac_power_el_w=0.0,
        sonoff_power_w=0.0,
        wp_ops_counter=14,
    )
    assert st_recovered.today.day_local == "2026-01-16"
    assert st_recovered.today.starts_today == 1
    assert len(st_recovered.history_7d) == 1
    assert st_recovered.history_7d[0].day_local == "2026-01-15"
    assert st_recovered.history_7d[0].starts_today == 3
    assert st_recovered.history_7d[0].epex_weighted_den == pytest.approx(0.5)
