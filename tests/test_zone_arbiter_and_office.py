"""Unit and regression tests for `zone_arbiter` and `hybrid_office`.

Covers 9-zone `ZoneDemand` sum-type arbitration (planned CV, solo upper-floor
demand, 3-step Sink-Gate, frost-guard bypass, DHW mutual exclusion), the
4-state hybrid attic office controller (preheat lead-time, floor-only piggyback,
MHI override, AC defrost, Away `-10 °C` frost fallback), and related schedule
and mode regression cases. Runs 100% offline in pure Python (`"requirements": []`).
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from custom_components.betonbatterij.domain import (
    contracts,
    time_utils,
    zones,
)
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.control import (
    hybrid_office,
    mode_controller,
    zone_arbiter,
)
from custom_components.betonbatterij.domain.planner import schedule_projection
from custom_components.betonbatterij.domain.twin import (
    engine,
    priors,
)
from tests.conftest import utc_ts as _utc_ts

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
_RC = cc.ReasonCode
_VK = cc.ValveIntentKind
_SRC = cc.SetpointSource
_MODE = cc.SystemMode
_OM = cc.OfficeMode


class _SpyTwin:
    """Read-only `ThermalTwinProtocol` spy wrapping a frozen planning snapshot."""

    def __init__(self, inner: engine.TwinPlanningSnapshot) -> None:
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
                "exog_len": len(exog_forecast),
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

    def effective_k_hx_by_group_w_k(self) -> Mapping[str, float]:
        return self._inner.effective_k_hx_by_group_w_k()

    def capture_planning_snapshot(self) -> contracts.ThermalTwinProtocol:
        return self._inner.capture_planning_snapshot()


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
    eng.zone_runtime("wk").estimator.state = contracts.ThermalState(
        t_air_wk, t_floor_wk, 0.0
    )
    eng.zone_runtime("kantoor").estimator.state = contracts.ThermalState(
        t_air_kt, t_floor_kt, 0.0
    )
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
    source: cc.SetpointSource = _SRC.SCHEDULE_ACTIVE,
    reason: cc.ReasonCode = _RC.SCHEDULE_ACTIVE,
    flex_margin_c: float = 0.0,
    preheat_urgent: bool = False,
    preheat_bundled_window: bool = False,
    override_until_utc: int | None = None,
) -> cc.ActiveTarget:
    return cc.ActiveTarget(
        t_set_c=t_set_c,
        t_comfort_day_c=t_set_c if t_comfort_day_c is None else t_comfort_day_c,
        source=source,
        reason=reason,
        flex_margin_c=flex_margin_c,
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
) -> cc.ZoneLiveState:
    return cc.ZoneLiveState(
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
    demands: Mapping[zones.ZoneKey, cc.ZoneDemand] | None = None,
    live: Mapping[zones.ZoneKey, cc.ZoneLiveState] | None = None,
    flex_margins: Mapping[zones.ZoneKey, float] | None = None,
) -> tuple[dict[zones.ZoneKey, cc.ZoneDemand], dict[zones.ZoneKey, cc.ZoneLiveState]]:
    """Builds warm, satisfied default `ZoneDemand` & `ZoneLiveState` maps."""
    profiles = cc.default_zone_profiles()
    out_d: dict[zones.ZoneKey, cc.ZoneDemand] = {}
    out_l: dict[zones.ZoneKey, cc.ZoneLiveState] = {}
    for zk in zones.CANONICAL_ZONE_KEYS:
        prof = profiles[zk]
        default_flex = 0.0 if zk.spec.guests_controlled else prof.flex_margin_c
        flex_c = (
            flex_margins[zk]
            if (flex_margins is not None and zk in flex_margins)
            else default_flex
        )
        out_d[zk] = _target(prof.comfort_temp_c, flex_margin_c=flex_c)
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
# 1. zone_arbiter.arbitrate — Sum-Types, Planned CV, Solo Demand & Sink-Gate
# ============================================================================


def test_arbiter_sum_types_global_stop_lockout_manual_off_and_protocol() -> None:
    """Verifies typed `ZoneDemand` handling and clean `ThermalTwinProtocol`."""
    twin = _make_twin()
    assert isinstance(twin, contracts.ThermalTwinProtocol)

    opts = cc.UserPlannerOptions()

    # GlobalStop closes every zone regardless of wp_cv_planned.
    demands_stop = {zk: cc.GlobalStop(_RC.SUMMER) for zk in zones.CANONICAL_ZONE_KEYS}
    _, live_z = _default_9()
    res_stop = zone_arbiter.arbitrate(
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

    # SensorLockout, NaN air temp, and ManualOff ("Uit is uit") during planned CV.
    dem_mix, live_mix = _default_9(
        demands={
            _ZK.BADKAMER: cc.SensorLockout(_RC.SENSOR_STALE),
            _ZK.SLAAPKAMER: cc.ManualOff(),
            _ZK.WERKKAMER_1E: cc.ManualOff(),
        },
        live={
            _ZK.KAMER_1E_MIDDEN: _live(_ZK.KAMER_1E_MIDDEN, t_air_c=math.nan),
        },
        air={_ZK.WK: 18.8, _ZK.WERKKAMER_1E: 8.5},
    )
    res_mix = zone_arbiter.arbitrate(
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


def test_arbiter_planned_cv_wk_piggyback_hysteresis_and_no_bathroom_bonus() -> None:
    """Planned CV: wk EPEX/primary, piggyback hysteresis, strict setpoint semantics."""
    assert "BATHROOM_BONUS" not in _VK.__members__
    assert "BATHROOM_BONUS" not in _RC.__members__

    twin = _make_twin()
    opts = cc.UserPlannerOptions()

    # In SLIM: wk warm -> PREHEAT_EPEX, werkkamer_1e bundled -> PREHEAT_BUNDLED,
    # slaapkamer cold -> PIGGYBACK, kantoor cold -> FLOOR_PIGGYBACK,
    # badkamer at 21.0 (> 20.5) stays closed (strict setpoint: no overheat bonus!).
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
    res = zone_arbiter.arbitrate(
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
    res_no_epex = zone_arbiter.arbitrate(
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
    assert res.zone_intents[_ZK.BADKAMER].valve_open is False
    assert res.zone_intents[_ZK.BADKAMER].kind is _VK.OFF
    assert res.zone_intents[_ZK.BADKAMER].reason is _RC.ON_TARGET
    assert res.zone_intents[_ZK.BADKAMER].t_set_display_c == 20.5
    assert res.zone_intents[_ZK.BADKAMER].t_set_internal_c == 20.5
    assert twin.sink_calls[-1][2] == zone_arbiter.DEFAULT_V_PRIM_L_MIN
    assert "bg" in twin.sink_calls[-1][1]

    # Below setpoint (20.0 < 20.5), badkamer opens cleanly as standard PIGGYBACK.
    dem_bk, live_bk = _default_9(air={_ZK.WK: 19.0, _ZK.BADKAMER: 20.0})
    res_bk = zone_arbiter.arbitrate(
        demands=dem_bk,
        live_zones=live_bk,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=5.0,
    )
    assert res_bk.zone_intents[_ZK.BADKAMER].valve_open is True
    assert res_bk.zone_intents[_ZK.BADKAMER].kind is _VK.PIGGYBACK
    assert res_bk.zone_intents[_ZK.BADKAMER].reason is _RC.UPPER_PIGGYBACK
    assert res_bk.zone_intents[_ZK.BADKAMER].t_set_display_c == 20.5
    assert res_bk.zone_intents[_ZK.BADKAMER].t_set_internal_c == 20.5

    # Piggyback hysteresis: slaapkamer at 18.10 (< 18.0 + 0.15) holds if valve open.
    dem_h, live_h = _default_9(
        air={_ZK.WK: 19.0, _ZK.SLAAPKAMER: 18.10},
        live={_ZK.SLAAPKAMER: _live(_ZK.SLAAPKAMER, t_air_c=18.10, valve_open=True)},
    )
    res_hold = zone_arbiter.arbitrate(
        demands=dem_h,
        live_zones=live_h,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=5.0,
    )
    assert res_hold.zone_intents[_ZK.SLAAPKAMER].valve_open is True
    assert res_hold.zone_intents[_ZK.WK].kind is _VK.PRIMARY_DEMAND

    # In Afwezig: badkamer above 15.5 °C stays closed; wk < 15.5 -> PRIMARY_DEMAND/AWAY,
    # wk >= 15.5 -> PREHEAT_EPEX (EPEX) or PRIMARY_DEMAND (non-EPEX), and
    # solo-upper wk sink uses t_comfort_day_c (19.5).
    t_wk = _target(
        15.5, t_comfort_day_c=19.5, source=_SRC.AWAY, reason=_RC.AWAY, flex_margin_c=1.5
    )
    t_bad = _target(15.5, source=_SRC.AWAY, reason=_RC.AWAY, flex_margin_c=1.5)
    dem_away, live_away = _default_9(
        demands={_ZK.WK: t_wk, _ZK.BADKAMER: t_bad},
        air={_ZK.WK: 15.0, _ZK.BADKAMER: 16.0},
    )
    for wk_air_c, has_epex, exp_kind, exp_reason in (
        (15.0, True, _VK.PRIMARY_DEMAND, _RC.AWAY),
        (16.5, True, _VK.PREHEAT_EPEX, _RC.EPEX_CHARGING),
        (16.5, False, _VK.PRIMARY_DEMAND, _RC.PRIMARY_DEMAND),
    ):
        res_away = zone_arbiter.arbitrate(
            demands=dem_away,
            live_zones={**live_away, _ZK.WK: _live(_ZK.WK, t_air_c=wk_air_c)},
            twin=twin,
            options=opts,
            system_mode=_MODE.AFWEZIG,
            wp_cv_planned=True,
            planned_t_sup_c=28,
            t_out_c=0.0,
            has_live_epex_prices=has_epex,
        )
        wk_intent = res_away.zone_intents[_ZK.WK]
        assert wk_intent.valve_open is True
        assert wk_intent.kind is exp_kind
        assert wk_intent.reason is exp_reason
        assert res_away.zone_intents[_ZK.BADKAMER].valve_open is False

    t_wk1 = _target(
        15.5,
        t_comfort_day_c=20.0,
        source=_SRC.AWAY,
        reason=_RC.SCHEDULE_PREHEAT,
        preheat_urgent=True,
    )
    dem_sink, live_sink = _default_9(
        demands={_ZK.WK: t_wk, _ZK.WERKKAMER_1E: t_wk1},
        air={_ZK.WK: 17.5, _ZK.WERKKAMER_1E: 16.0},
    )
    res_sink = zone_arbiter.arbitrate(
        demands=dem_sink,
        live_zones=live_sink,
        twin=twin,
        options=opts,
        system_mode=_MODE.AFWEZIG,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    wk_sink = res_sink.zone_intents[_ZK.WK]
    assert res_sink.forced_wp_run is True
    assert wk_sink.kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert wk_sink.t_set_display_c == 15.5
    assert wk_sink.t_set_internal_c == pytest.approx(21.0)


def test_arbiter_solo_upper_waiting_3_exceptions_and_3_step_sink_gate() -> None:
    """Solo upper demand: WAITING_FOR_PRIMARY, 3 solo exceptions & 3-step Sink-Gate."""
    opts = cc.UserPlannerOptions()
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
    res_wait = zone_arbiter.arbitrate(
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
    res_s1 = zone_arbiter.arbitrate(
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
    res_s3 = zone_arbiter.arbitrate(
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

    # Exception (ii) boost: when wk & upper flex zones are at air ceiling
    # (>= 19.5 + 1.5 = 21.0 °C), boost room cannot pull sinks -> DEFERRED_NO_SINK
    # if upper rooms don't reach Q_min.
    dem_def, live_def = _default_9(
        demands={
            _ZK.WERKKAMER_1E: _target(20.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE),
        },
        air={_ZK.WK: 21.0, _ZK.WERKKAMER_1E: 18.0, _ZK.BADKAMER: 22.5},
    )
    res_def = zone_arbiter.arbitrate(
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


def test_arbiter_frost_guard_never_deferred_by_sink_gate() -> None:
    """Active/Away < 15 °C FROST_GUARD bypasses Sink-Gate while ManualOff stays OFF."""
    opts = cc.UserPlannerOptions()
    # wk above BOTH air ceiling (25.0 °C) and PVC surface ceiling (~27.1 °C).
    twin = _make_twin(t_air_wk=25.0, t_floor_wk=28.0, proxies={"werkkamer_1e": 16.0})

    # Case 1 ("Uit is uit"): ManualOff stays OFF even at < 10 °C (9.2 °C).
    dem_m, live_m = _default_9(
        demands={_ZK.WERKKAMER_1E: cc.ManualOff()},
        air={_ZK.WK: 25.0, _ZK.WERKKAMER_1E: 9.2},
    )
    res_m = zone_arbiter.arbitrate(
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

    # Case 2: ActiveTarget emergency (< 15 °C) is never deferred by Sink-Gate.
    dem_e, live_e = _default_9(
        air={_ZK.WK: 25.0, _ZK.LOGEERKAMER: 14.3},
    )
    res_e = zone_arbiter.arbitrate(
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


def test_arbiter_planned_cv_piggyback_never_latches_solo_hysteresis() -> None:
    """`solo_active_zones_from_result` is all-False after planned-CV piggybacking."""
    twin = _make_twin()
    opts = cc.UserPlannerOptions()

    # Tick 1 (planned CV): slaapkamer opens as PIGGYBACK with mild 0.3 °C deficit.
    dem, live_z = _default_9(air={_ZK.WK: 19.0, _ZK.SLAAPKAMER: 17.7})
    res_a = zone_arbiter.arbitrate(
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

    # Tick 2 (solo path): feeding solo_after_a must NOT latch Exception (iii)!
    res_b = zone_arbiter.arbitrate(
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

    # Genuine solo run (> 0.6 °C deficit) marks slaapkamer True, excludes
    # ANTI_SHORT_CYCLE_SINK wk, and holds slaapkamer open at 17.7 °C on next tick.
    dem_cold, live_cold = _default_9(air={_ZK.WK: 19.5, _ZK.SLAAPKAMER: 17.0})
    res_b_solo = zone_arbiter.arbitrate(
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

    res_b_hold = zone_arbiter.arbitrate(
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


def test_arbiter_wk_boost_planned_only_and_dhw_active_blocks_solo_cv() -> None:
    """`wk` boost follows `block_search` planned CV; FROST_GUARD & DHW mutex hold."""
    twin = _make_twin(t_air_wk=19.0, t_floor_wk=20.0)
    opts = cc.UserPlannerOptions()

    # Single authority: wk boost opens via planned CV when block_search planned CV,
    # and does NOT bypass block_search via solo path when wp_cv_planned=False.
    dem_boost, live_boost = _default_9(
        demands={
            _ZK.WK: _target(21.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE),
        },
        air={_ZK.WK: 19.5},
    )
    res_boost_a = zone_arbiter.arbitrate(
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

    res_boost_b = zone_arbiter.arbitrate(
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

    # FROST_GUARD (< 15.0 °C) on wk still forces solo CV safely!
    dem_frost, live_frost = _default_9(
        demands={
            _ZK.WK: _target(19.5, source=_SRC.SCHEDULE_ACTIVE),
        },
        air={_ZK.WK: 14.5},
    )
    res_frost = zone_arbiter.arbitrate(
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

    # dhw_active_now=True blocks solo CV (even boost + < 15 °C emergency!).
    dem_dhw, live_dhw = _default_9(
        demands={
            _ZK.WK: _target(21.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE),
            _ZK.WERKKAMER_1E: cc.ManualOff(),
        },
        air={
            _ZK.WK: 19.0,
            _ZK.WERKKAMER_1E: 9.0,
            _ZK.LOGEERKAMER: 14.0,
            _ZK.SLAAPKAMER: 21.0,
        },
    )
    res_dhw = zone_arbiter.arbitrate(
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


def test_arbiter_wk_blocked_skips_planned_cv_and_enforces_sink_gate() -> None:
    """`wk` ManualOff/SensorLockout skips planned CV even when `wp_cv_planned=True`."""
    twin = _make_twin(t_air_wk=18.0, t_floor_wk=19.5)
    opts = cc.UserPlannerOptions()

    for wk_demand, expected_kind, expected_reason in (
        (cc.ManualOff(), _VK.OFF, _RC.MANUAL_OFF),
        (cc.SensorLockout(_RC.SENSOR_STALE), _VK.STALE_LOCKOUT, _RC.SENSOR_STALE),
    ):
        dem, live_z = _default_9(
            demands={_ZK.WK: wk_demand},
            air={
                _ZK.WK: 18.0,
                _ZK.BADKAMER: 19.0,  # urgent deficit 1.5 °C (> 0.6), ~540 W sink alone
            },
        )
        res = zone_arbiter.arbitrate(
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


def test_arbiter_step2_manifold_first_clears_qmin_without_opening_wk() -> None:
    """Step 2 opens same-manifold `verdeler_1e` flex sinks & sweeps to 28 °C."""
    opts = cc.UserPlannerOptions()
    twin = _make_twin(
        t_air_wk=19.5,
        t_floor_wk=20.0,
        proxies={
            "gang": 19.0,
            "slaapkamer": 17.5,
            "werkkamer_1e": 17.5,
            "kamer_1e_midden": 17.5,
            "kamer_1e_zuid": 17.5,
            "badkamer": 17.5,
            "badkamer_boven": 18.5,
        },
    )

    # werkkamer_1e demands on verdeler_1e; sibling verdeler_1e rooms are above
    # setpoint (not Step 1) yet below `t_set + flex_margin_c - hyst`. wk is also
    # eligible (19.5 < 20.8) but Step 2 must clear Q_min on verdeler_1e alone!
    dem, live_z = _default_9(
        demands={
            _ZK.WERKKAMER_1E: _target(
                16.5, t_comfort_day_c=20.0, flex_margin_c=0.5, preheat_urgent=True
            ),
        },
        air={
            _ZK.WK: 19.5,
            _ZK.WERKKAMER_1E: 17.5,
            _ZK.SLAAPKAMER: 18.2,  # comfort 18.0 + 1.0 -> turn-on 18.8
            _ZK.BADKAMER: 20.8,  # comfort 20.5 + 1.5 -> turn-on 21.8
            _ZK.KAMER_1E_MIDDEN: 18.6,  # comfort 18.5 + 0.5 -> turn-on 18.8
            _ZK.KAMER_1E_ZUID: 18.6,  # comfort 18.5 + 0.5 -> turn-on 18.8
        },
    )
    res = zone_arbiter.arbitrate(
        demands=dem,
        live_zones=live_z,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=5.0,
    )
    assert res.forced_wp_run is True
    assert res.cv_active_for_zones is True
    assert res.forced_t_sup_c == 28
    assert res.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.PREHEAT_URGENT
    assert res.zone_intents[_ZK.WERKKAMER_1E].valve_open is True
    assert res.zone_intents[_ZK.WK].valve_open is False

    expected_flex_ceilings = {
        _ZK.SLAAPKAMER: 19.0,
        _ZK.BADKAMER: 22.0,
        _ZK.KAMER_1E_MIDDEN: 19.0,
        _ZK.KAMER_1E_ZUID: 19.0,
    }
    for zk, ceiling_c in expected_flex_ceilings.items():
        zi = res.zone_intents[zk]
        assert zi.valve_open is True
        assert zi.kind is _VK.ANTI_SHORT_CYCLE_SINK
        assert zi.reason is _RC.ANTI_SHORT_CYCLE_SINK
        assert zi.t_set_internal_c == ceiling_c

    # solo_active_zones_from_result must exclude all ANTI_SHORT_CYCLE_SINK zones.
    solo_flags = zone_arbiter.solo_active_zones_from_result(res)
    assert solo_flags[_ZK.WERKKAMER_1E] is True
    for zk in (*expected_flex_ceilings, _ZK.WK):
        assert solo_flags[zk] is False


def test_arbiter_step3_fallback_schmitt_hysteresis_and_wk_pvc_cap() -> None:
    """Step 3 opens cross-manifold sinks honoring Schmitt hyst & `wk` PVC cap."""
    opts = cc.UserPlannerOptions()
    twin = _make_twin(
        t_air_wk=19.5,
        t_floor_wk=20.0,
        t_air_kt=14.5,
        t_floor_kt=16.5,
        proxies={
            "gang": 19.0,
            "slaapkamer": 18.0,
            "werkkamer_1e": 18.0,
            "kamer_1e_midden": 18.0,
            "kamer_1e_zuid": 18.0,
            "badkamer": 18.0,
            "badkamer_boven": 18.0,
            "logeerkamer": 18.0,
        },
    )

    # (a) verdeler_1e flex zones at ceiling -> Step 2 insufficient -> Step 3 pulls wk.
    dem_v1_full, live_v1_full = _default_9(
        demands={
            _ZK.WERKKAMER_1E: _target(
                16.5, t_comfort_day_c=20.0, flex_margin_c=0.5, preheat_urgent=True
            ),
        },
        air={
            _ZK.WK: 19.5,
            _ZK.WERKKAMER_1E: 17.5,
            _ZK.SLAAPKAMER: 19.0,  # at 18.0 + 1.0 ceiling
            _ZK.BADKAMER: 22.0,  # at 20.5 + 1.5 ceiling
            _ZK.KAMER_1E_MIDDEN: 19.0,  # at 18.5 + 0.5 ceiling
            _ZK.KAMER_1E_ZUID: 19.0,  # at 18.5 + 0.5 ceiling
        },
    )
    res_v1_full = zone_arbiter.arbitrate(
        demands=dem_v1_full,
        live_zones=live_v1_full,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_v1_full.forced_wp_run is True
    assert res_v1_full.zone_intents[_ZK.SLAAPKAMER].valve_open is False
    assert res_v1_full.zone_intents[_ZK.BADKAMER].valve_open is False
    assert res_v1_full.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_v1_full.zone_intents[_ZK.WK].valve_open is True

    # (b) verdeler_2e solo demand with no guests (badkamer_boven & logeerkamer
    # have flex_margin_c=0.0): Step 2 adds nothing on verdeler_2e; Step 3 opens
    # other-manifold flex sinks including wk to clear Q_min!
    # Verify both (i) a non-frost verdeler_2e boost (no frost_override -> fails if
    # Step 3 misses Q_min) and (ii) kantoor frost guard clearing Q_min at T_sup=26.
    dem_v2, live_v2 = _default_9(
        demands={
            _ZK.LOGEERKAMER: _target(
                20.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE, flex_margin_c=0.0
            ),
        },
        air={
            _ZK.WK: 19.5,
            _ZK.LOGEERKAMER: 18.0,  # non-frost boost on verdeler_2e
            _ZK.BADKAMER_BOVEN: 15.6,  # stays closed (no guests -> flex=0.0)
            _ZK.SLAAPKAMER: 18.2,  # verdeler_1e flex eligible
        },
    )
    res_v2 = zone_arbiter.arbitrate(
        demands=dem_v2,
        live_zones=live_v2,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_v2.forced_wp_run is True
    assert res_v2.forced_t_sup_c is not None
    assert res_v2.zone_intents[_ZK.LOGEERKAMER].kind is _VK.PIGGYBACK
    assert res_v2.zone_intents[_ZK.LOGEERKAMER].kind is not _VK.FROST_GUARD
    assert res_v2.estimated_sink_w >= twin.tcap_min_thermal_power_w(
        2.0, float(res_v2.forced_t_sup_c)
    )
    assert res_v2.zone_intents[_ZK.BADKAMER_BOVEN].valve_open is False
    assert res_v2.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_v2.zone_intents[_ZK.WK].valve_open is True
    assert res_v2.zone_intents[_ZK.SLAAPKAMER].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_v2.zone_intents[_ZK.SLAAPKAMER].valve_open is True

    dem_kt, live_kt = _default_9(
        air={
            _ZK.WK: 19.5,
            _ZK.KANTOOR: 14.5,  # < 15.0 frost guard with AC unavailable
            _ZK.BADKAMER_BOVEN: 15.6,  # would be within +1.5 if guests were active
            _ZK.LOGEERKAMER: 15.6,
            _ZK.SLAAPKAMER: 18.2,  # verdeler_1e flex eligible
        },
    )
    res_kt = zone_arbiter.arbitrate(
        demands=dem_kt,
        live_zones=live_kt,
        twin=twin,
        options=opts,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
        office_ac_available=False,
    )
    assert res_kt.forced_wp_run is True
    assert res_kt.forced_t_sup_c == 26
    assert res_kt.estimated_sink_w >= twin.tcap_min_thermal_power_w(2.0, 26.0)
    assert res_kt.zone_intents[_ZK.KANTOOR].kind is _VK.FROST_GUARD
    assert res_kt.zone_intents[_ZK.BADKAMER_BOVEN].valve_open is False
    assert res_kt.zone_intents[_ZK.LOGEERKAMER].valve_open is False
    assert res_kt.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_kt.zone_intents[_ZK.WK].valve_open is True
    assert res_kt.zone_intents[_ZK.SLAAPKAMER].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_kt.zone_intents[_ZK.SLAAPKAMER].valve_open is True

    # (c) Schmitt hysteresis: hyst = min(0.20, 0.5 * margin_c).
    # Large margin (wk=1.5 -> ceiling 21.0, hyst 0.20, turn-on 20.80):
    def _run_wk_sink(wk_margin: float, wk_air: float, *, wk_open: bool) -> Any:
        dem_h, live_h = _default_9(
            demands={
                _ZK.WERKKAMER_1E: _target(
                    16.5, t_comfort_day_c=20.0, flex_margin_c=0.5, preheat_urgent=True
                ),
            },
            flex_margins={_ZK.WK: wk_margin},
            air={_ZK.WERKKAMER_1E: 17.5},
            live={_ZK.WK: _live(_ZK.WK, t_air_c=wk_air, valve_open=wk_open)},
        )
        return zone_arbiter.arbitrate(
            demands=dem_h,
            live_zones=live_h,
            twin=twin,
            options=opts,
            system_mode=_MODE.SLIM,
            wp_cv_planned=False,
            planned_t_sup_c=None,
            t_out_c=2.0,
        )

    assert _run_wk_sink(1.5, 20.85, wk_open=False).forced_wp_run is False
    res_lg_hold = _run_wk_sink(1.5, 20.85, wk_open=True)
    assert res_lg_hold.forced_wp_run is True
    assert res_lg_hold.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert _run_wk_sink(1.5, 21.00, wk_open=True).forced_wp_run is False

    # Small margin (wk=0.20 -> ceiling 19.70, hyst 0.10 = 0.5 * 0.20, turn-on 19.60):
    res_sm_on = _run_wk_sink(0.20, 19.55, wk_open=False)
    assert res_sm_on.forced_wp_run is True
    assert res_sm_on.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_sm_on.zone_intents[_ZK.WK].t_set_internal_c == 19.70
    assert _run_wk_sink(0.20, 19.65, wk_open=False).forced_wp_run is False
    res_sm_hold = _run_wk_sink(0.20, 19.65, wk_open=True)
    assert res_sm_hold.forced_wp_run is True
    assert res_sm_hold.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert _run_wk_sink(0.20, 19.70, wk_open=True).forced_wp_run is False

    # (d) wk PVC surface cap: blocks wk sink when t_surface >= max_surface - 0.40.
    wk_surf_c = twin.get_zone_snapshot("wk").t_surface_est_c
    surf_cap_c = wk_surf_c + zone_arbiter.WK_ANTI_PENDEL_SURF_MARGIN_C
    opts_allow = dataclasses.replace(opts, max_surface_temp_c=surf_cap_c + 0.05)
    opts_block = dataclasses.replace(opts, max_surface_temp_c=surf_cap_c - 0.05)
    dem_pvc, live_pvc = _default_9(
        demands={
            _ZK.WERKKAMER_1E: _target(
                16.5, t_comfort_day_c=20.0, flex_margin_c=0.5, preheat_urgent=True
            ),
        },
        air={_ZK.WK: 19.5, _ZK.WERKKAMER_1E: 17.5},
    )
    res_pvc_ok = zone_arbiter.arbitrate(
        demands=dem_pvc,
        live_zones=live_pvc,
        twin=twin,
        options=opts_allow,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_pvc_ok.forced_wp_run is True
    assert res_pvc_ok.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK

    res_pvc_blk = zone_arbiter.arbitrate(
        demands=dem_pvc,
        live_zones=live_pvc,
        twin=twin,
        options=opts_block,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_pvc_blk.forced_wp_run is False
    assert res_pvc_blk.zone_intents[_ZK.WK].valve_open is False
    assert res_pvc_blk.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.DEFERRED_NO_SINK

    # NaN `t_surface_est_c` must fail-safe closed (never allow wk as flex sink).
    twin_nan = _make_twin(t_air_wk=float("nan"), t_floor_wk=float("nan"))
    assert math.isnan(twin_nan.get_zone_snapshot("wk").t_surface_est_c)
    res_pvc_nan = zone_arbiter.arbitrate(
        demands=dem_pvc,
        live_zones=live_pvc,
        twin=twin_nan,
        options=opts_allow,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_pvc_nan.forced_wp_run is False
    assert res_pvc_nan.zone_intents[_ZK.WK].valve_open is False
    assert res_pvc_nan.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.DEFERRED_NO_SINK


def test_schedule_projection_guest_flex_protection_and_afwezig_anchor() -> None:
    """Guest rooms zero flex when no guests; AFWEZIG anchors sink on away_temp_c."""
    base_opts = cc.UserPlannerOptions()
    # Give logeerkamer a non-zero profile flex margin so gating is proven on both.
    prof_log = dataclasses.replace(
        base_opts.zone_profiles[_ZK.LOGEERKAMER], flex_margin_c=0.5
    )
    opts = dataclasses.replace(
        base_opts,
        zone_profiles={**base_opts.zone_profiles, _ZK.LOGEERKAMER: prof_log},
    )
    now_utc = _utc_ts(2026, 2, 10, 12, 0)
    live_all = {zk: _live(zk, t_air_c=19.0) for zk in zones.CANONICAL_ZONE_KEYS}
    mode_slim = cc.EffectiveModeSnapshot(
        configured_mode=_MODE.SLIM,
        effective_mode=_MODE.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=_RC.EPEX_CHARGING,
    )

    # 1. guests_active=False -> both badkamer_boven and logeerkamer get 0.0 flex
    #    (both under FIXED_COMFORT and even if a schedule is active on the zone).
    ctx_no_guests = schedule_projection.ScheduleContext(
        now_utc=now_utc,
        mode=mode_slim,
        options=opts,
        live_states=live_all,
        guests_active=False,
    )
    dem_bb_off = schedule_projection.resolve_zone_demand(
        ctx_no_guests, _ZK.BADKAMER_BOVEN
    )
    dem_lg_off = schedule_projection.resolve_zone_demand(ctx_no_guests, _ZK.LOGEERKAMER)
    assert isinstance(dem_bb_off, cc.ActiveTarget)
    assert isinstance(dem_lg_off, cc.ActiveTarget)
    assert dem_bb_off.flex_margin_c == 0.0
    assert dem_lg_off.flex_margin_c == 0.0

    # Active schedule on a guests_controlled zone still yields 0.0 flex without guests.
    bb_sched = cc.WeeklySchedule(
        days={day: (cc.TimeBlock(0, 24 * 60),) for day in range(7)}
    )
    opts_bb_sched = dataclasses.replace(
        opts,
        zone_profiles={
            **opts.zone_profiles,
            _ZK.BADKAMER_BOVEN: dataclasses.replace(
                opts.zone_profiles[_ZK.BADKAMER_BOVEN], weekly_schedule=bb_sched
            ),
        },
    )
    dem_bb_sched_off = schedule_projection.resolve_zone_demand(
        dataclasses.replace(ctx_no_guests, options=opts_bb_sched), _ZK.BADKAMER_BOVEN
    )
    assert isinstance(dem_bb_sched_off, cc.ActiveTarget)
    assert dem_bb_sched_off.source is _SRC.SCHEDULE_ACTIVE
    assert dem_bb_sched_off.flex_margin_c == 0.0

    # 2. guests_active=True -> guest rooms receive their configured flex margins.
    ctx_guests = dataclasses.replace(ctx_no_guests, guests_active=True)
    dem_bb_on = schedule_projection.resolve_zone_demand(ctx_guests, _ZK.BADKAMER_BOVEN)
    dem_lg_on = schedule_projection.resolve_zone_demand(ctx_guests, _ZK.LOGEERKAMER)
    assert isinstance(dem_bb_on, cc.ActiveTarget)
    assert isinstance(dem_lg_on, cc.ActiveTarget)
    assert dem_bb_on.flex_margin_c == 1.5
    assert dem_lg_on.flex_margin_c == 0.5

    # 3. AFWEZIG anchor: wk anchors sink on t_comfort_day_c (19.5 + 1.5 = 21.0 °C,
    # turn-on 20.8 °C) while non-wk zones anchor on away_temp_c (15.5 + margin) and
    # guest rooms stay at 0.0 flex.
    mode_away = cc.EffectiveModeSnapshot(
        configured_mode=_MODE.AFWEZIG,
        effective_mode=_MODE.AFWEZIG,
        cooling_active=False,
        manual_summer_lock=False,
        reason=_RC.AWAY,
    )
    ctx_away = schedule_projection.ScheduleContext(
        now_utc=now_utc,
        mode=mode_away,
        options=opts,
        live_states=live_all,
        guests_active=False,
    )
    away_demands = schedule_projection.resolve_all_zone_demands(ctx_away)
    wk_away = away_demands[_ZK.WK]
    bb_away = away_demands[_ZK.BADKAMER_BOVEN]
    lg_away = away_demands[_ZK.LOGEERKAMER]
    assert isinstance(wk_away, cc.ActiveTarget)
    assert isinstance(bb_away, cc.ActiveTarget)
    assert isinstance(lg_away, cc.ActiveTarget)
    assert wk_away.t_set_c == 15.5
    assert wk_away.t_comfort_day_c == 19.5
    assert wk_away.flex_margin_c == 1.5
    assert bb_away.flex_margin_c == 0.0
    assert lg_away.flex_margin_c == 0.0

    twin = _make_twin(t_air_wk=20.5, t_floor_wk=17.5)
    away_demands_urg = {
        **away_demands,
        _ZK.WERKKAMER_1E: _target(
            20.0, source=_SRC.BOOST, reason=_RC.BOOST_ACTIVE, flex_margin_c=0.5
        ),
    }
    warm_upper = {zk: _live(zk, t_air_c=18.5) for zk in zones.CANONICAL_ZONE_KEYS}
    warm_upper[_ZK.WERKKAMER_1E] = _live(_ZK.WERKKAMER_1E, t_air_c=17.5)

    # At wk=20.5 (< 19.5 + 1.5 - 0.2 = 20.8): wk opens as sink with internal=21.0.
    live_below = {**warm_upper, _ZK.WK: _live(_ZK.WK, t_air_c=20.5)}
    res_below = zone_arbiter.arbitrate(
        demands=away_demands_urg,
        live_zones=live_below,
        twin=twin,
        options=opts,
        system_mode=_MODE.AFWEZIG,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_below.forced_wp_run is True
    assert res_below.zone_intents[_ZK.WK].kind is _VK.ANTI_SHORT_CYCLE_SINK
    assert res_below.zone_intents[_ZK.WK].t_set_internal_c == pytest.approx(21.0)

    # At wk=21.0 (>= 19.5 + 1.5): wk stays closed and solo run is deferred.
    live_above = {**warm_upper, _ZK.WK: _live(_ZK.WK, t_air_c=21.0)}
    res_above = zone_arbiter.arbitrate(
        demands=away_demands_urg,
        live_zones=live_above,
        twin=twin,
        options=opts,
        system_mode=_MODE.AFWEZIG,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert res_above.forced_wp_run is False
    assert res_above.zone_intents[_ZK.WK].valve_open is False
    assert res_above.zone_intents[_ZK.WERKKAMER_1E].kind is _VK.DEFERRED_NO_SINK


# ============================================================================
# 2. evaluate_hybrid_office — 4 States, Floor-Only Piggyback, Preheat & Guards
# ============================================================================


def test_office_4_states_strict_floor_only_piggyback() -> None:
    """Strict floor-only FLOOR_PIGGYBACK: AC stays OFF even on cold deficit > 0.6 °C."""
    assert tuple(_OM) == (
        _OM.OFF,
        _OM.AC_PREHEAT,
        _OM.AC_MAINTAIN,
        _OM.FLOOR_PIGGYBACK,
    )

    now = _utc_ts(2026, 1, 15, 9, 0)
    dem = _target(20.0, source=_SRC.SCHEDULE_ACTIVE)

    # Mild deficit (0.4 °C): floor open, AC stays OFF.
    i_mild = hybrid_office.evaluate_hybrid_office(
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
    i_cold = hybrid_office.evaluate_hybrid_office(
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
    i_done = hybrid_office.evaluate_hybrid_office(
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
    i_off = hybrid_office.evaluate_hybrid_office(
        now_utc=now + 240,
        kt_demand=dem,
        live_state=_live(_ZK.KANTOOR, t_air_c=20.20, valve_open=True),
        floor_heat_available=True,
        prev_intent=i_done,
    )
    assert i_off.mode is _OM.OFF
    assert i_off.request_floor_valve is False
    assert i_off.hvac_mode == "off"


def test_office_preheat_lead_time_arbiter_order_maintain_and_vacation() -> None:
    """5-min substep AC preheat lead-time, arbiter order, maintain, and vacation."""
    # zone_arbiter.arbitrate does not accept or mutate OfficeAcIntent.
    sig = inspect.signature(zone_arbiter.arbitrate)
    assert "office_ac_intent" not in sig.parameters

    # Lead time calls twin with dt_s=300.0, q_fh_max_w=0.0, p_el_ac_w=600.0,
    # expanding the first 4 15-min slots to 12 5-min substeps.
    twin = _make_twin(t_air_kt=16.0, t_floor_kt=16.5)
    exog_kt = [
        contracts.ExogenousStepInput(t_out_c=2.0, t_down_c=18.5, t_up_c=0.0)
        for _ in range(12)
    ]
    lead = cc.estimate_office_ac_preheat_lead_time_min(
        twin=twin, t_air_c=16.0, target_temp_c=20.0, exog_kt=exog_kt
    )
    assert 15 <= lead <= 60
    assert lead % 15 == 0
    assert len(twin.preheat_calls) == 1
    assert twin.preheat_calls[0]["zone"] == "kantoor"
    assert twin.preheat_calls[0]["exog_len"] == 12
    assert twin.preheat_calls[0]["dt_s"] == 300.0
    assert twin.preheat_calls[0]["q_fh_max_w"] == 0.0
    assert twin.preheat_calls[0]["p_el_ac_w"] == 600.0
    assert twin.preheat_calls[0]["max_surface_temp_c"] == 27.0

    # Returns 0 min when already warm without querying twin.
    assert (
        cc.estimate_office_ac_preheat_lead_time_min(
            twin=twin, t_air_c=20.5, target_temp_c=20.0, exog_kt=exog_kt
        )
        == 0
    )

    # With floor_heat_available=False, active comfort uses AC_MAINTAIN
    # with fan hysteresis (>0.50 -> low, <=0.30 -> quiet).
    now = _utc_ts(2026, 1, 19, 7, 30)
    dem_act = _target(20.0, source=_SRC.SCHEDULE_ACTIVE)
    i_low = hybrid_office.evaluate_hybrid_office(
        now_utc=now + 900,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.3),
        floor_heat_available=False,
    )
    assert i_low.mode is _OM.AC_MAINTAIN
    assert i_low.fan_mode == "low"
    assert i_low.request_floor_valve is False
    i_dead = hybrid_office.evaluate_hybrid_office(
        now_utc=now + 960,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.6),
        floor_heat_available=False,
        prev_intent=i_low,
    )
    assert i_dead.fan_mode == "low"  # Deadband holds "low"
    i_quiet = hybrid_office.evaluate_hybrid_office(
        now_utc=now + 1020,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.8),
        floor_heat_available=False,
        prev_intent=i_dead,
    )
    assert i_quiet.fan_mode == "quiet"


def test_office_mhi_override_defrost_and_away_frost_fallback() -> None:
    """Tests MHI override + silent floor, ac_defrosting freeze, and Away -10 °C."""
    now = _utc_ts(2026, 1, 15, 11, 0)
    dem_act = _target(20.0, source=_SRC.SCHEDULE_ACTIVE)

    # MHI override with floor available -> silent FLOOR_PIGGYBACK, no AC commands.
    i_ov = hybrid_office.evaluate_hybrid_office(
        now_utc=now,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=18.5),
        floor_heat_available=True,
        ac_status=hybrid_office.OfficeAcStatus(override_active=True),
    )
    assert i_ov.mode is _OM.FLOOR_PIGGYBACK
    assert i_ov.request_floor_valve is True
    assert i_ov.send_command is False
    assert i_ov.override_respected is True
    assert i_ov.reason is _RC.OFFICE_OVERRIDE

    # ac_defrosting=True freezes AC commands cleanly without clearing prev state.
    prev_ac = cc.OfficeAcIntent(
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
    i_def = hybrid_office.evaluate_hybrid_office(
        now_utc=now + 60,
        kt_demand=dem_act,
        live_state=_live(_ZK.KANTOOR, t_air_c=19.0),
        floor_heat_available=False,
        ac_status=hybrid_office.OfficeAcStatus(defrosting=True),
        prev_intent=prev_ac,
    )
    assert i_def.send_command is False
    assert i_def.reason is _RC.OFFICE_AC_DEFROST
    assert i_def.hvac_mode == "heat"
    assert i_def.fan_mode == "low"

    # Away at -10 °C outdoor (attic drops to 14.6 °C < 15.0 °C):
    # (a) AC available -> quiet AC_MAINTAIN frost guard until 15.5 °C exit.
    dem_away = _target(15.5, source=_SRC.AWAY, reason=_RC.AWAY)
    i_fr_ac = hybrid_office.evaluate_hybrid_office(
        now_utc=now,
        kt_demand=dem_away,
        live_state=_live(_ZK.KANTOOR, t_air_c=14.6),
        floor_heat_available=False,
        ac_status=hybrid_office.OfficeAcStatus(available=True),
    )
    assert i_fr_ac.mode is _OM.AC_MAINTAIN
    assert i_fr_ac.hvac_mode == "heat"
    assert i_fr_ac.fan_mode == "quiet"
    assert i_fr_ac.target_temp_c == 15.5

    # Also holds hard 15.0 °C frost floor via AC_MAINTAIN even when floor runs.
    i_fr_ac_fl = hybrid_office.evaluate_hybrid_office(
        now_utc=now,
        kt_demand=dem_away,
        live_state=_live(_ZK.KANTOOR, t_air_c=14.6),
        floor_heat_available=True,
        ac_status=hybrid_office.OfficeAcStatus(available=True),
    )
    assert i_fr_ac_fl.mode is _OM.AC_MAINTAIN
    assert i_fr_ac_fl.hvac_mode == "heat"
    assert i_fr_ac_fl.fan_mode == "quiet"
    assert i_fr_ac_fl.request_floor_valve is False

    # (b) AC unavailable -> floor frost fallback (`FROST_GUARD`) + Arbiter opens kt.
    i_fr_fl = hybrid_office.evaluate_hybrid_office(
        now_utc=now,
        kt_demand=dem_away,
        live_state=_live(_ZK.KANTOOR, t_air_c=14.6),
        floor_heat_available=False,
        ac_status=hybrid_office.OfficeAcStatus(available=False),
    )
    assert i_fr_fl.mode is _OM.OFF
    assert i_fr_fl.request_floor_valve is True
    assert i_fr_fl.send_command is False
    assert i_fr_fl.reason is _RC.FROST_GUARD

    # GlobalStop / SensorLockout / ManualOff ("Uit is uit") safety handling.
    assert (
        hybrid_office.evaluate_hybrid_office(
            now_utc=now,
            kt_demand=cc.GlobalStop(_RC.SUMMER),
            live_state=_live(_ZK.KANTOOR, t_air_c=22.0),
            floor_heat_available=False,
        ).mode
        is _OM.OFF
    )
    i_mf = hybrid_office.evaluate_hybrid_office(
        now_utc=now,
        kt_demand=cc.ManualOff(),
        live_state=_live(_ZK.KANTOOR, t_air_c=9.0),
        floor_heat_available=False,
    )
    assert i_mf.mode is _OM.OFF
    assert i_mf.request_floor_valve is False
    assert i_mf.hvac_mode == "off"
    assert i_mf.send_command is True
    assert i_mf.reason is _RC.MANUAL_OFF


# ============================================================================
# 3. Schedule Preheat and Mode Cooldown Regressions
# ============================================================================


def test_preheat_urgent_holds_schmitt_band_without_cold_start() -> None:
    """`preheat_urgent` stays True in `[t_day-0.15, t_day+0.15)` without cold start."""
    opts = cc.UserPlannerOptions()
    prof_wk1 = dataclasses.replace(
        opts.zone_profiles[_ZK.WERKKAMER_1E], comfort_temp_c=19.0
    )
    opts_wk1 = dataclasses.replace(
        opts, zone_profiles={**opts.zone_profiles, _ZK.WERKKAMER_1E: prof_wk1}
    )
    wk1_sched = cc.WeeklySchedule(
        days={d: (cc.TimeBlock(540, 1020),) for d in range(7)}
    )
    assert prof_wk1.schedule_entity_id is not None
    schedules: dict[str, cc.WeeklySchedule] = {prof_wk1.schedule_entity_id: wk1_sched}
    ts_0830 = time_utils.local_wall_to_utc(2026, 2, 10, 8, 30)
    mode = cc.EffectiveModeSnapshot(
        configured_mode=_MODE.SLIM,
        effective_mode=_MODE.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=_RC.EPEX_CHARGING,
    )

    def _wk1_demand(t_air: float) -> cc.ActiveTarget:
        ctx = schedule_projection.ScheduleContext(
            now_utc=ts_0830,
            mode=mode,
            options=opts_wk1,
            live_states={_ZK.WERKKAMER_1E: _live(_ZK.WERKKAMER_1E, t_air_c=t_air)},
            schedules_by_entity=schedules,
        )
        dem = schedule_projection.resolve_zone_demand(ctx, _ZK.WERKKAMER_1E)
        assert isinstance(dem, cc.ActiveTarget)
        return dem

    # Inside upper Schmitt band [18.85, 19.15): urgent=True so arbiter owns hysteresis.
    dem_band = _wk1_demand(18.9)
    assert dem_band.preheat_urgent is True
    # Above upper Schmitt ceiling (>= 19.15): urgent=False.
    assert _wk1_demand(19.2).preheat_urgent is False

    twin = _make_twin(t_air_wk=19.5, t_floor_wk=20.0)
    dem_map, live_map = _default_9(
        demands={_ZK.WERKKAMER_1E: dem_band},
        air={_ZK.WK: 19.5, _ZK.WERKKAMER_1E: 18.9},
    )
    # Cold start at 18.9 °C (>= 18.85) does NOT start solo run.
    res_cold = zone_arbiter.arbitrate(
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
    res_hold = zone_arbiter.arbitrate(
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


def test_manual_summer_exit_cooldown_preserved_across_afwezig() -> None:
    """`Slim -> Afwezig -> Slim` preserves `manual_summer_exit_utc` cooldown."""
    opts = cc.UserPlannerOptions()
    t0 = _utc_ts(2026, 5, 22, 12, 0)
    warm_ring = tuple((t0 - (199 - i) * 900, 17.5) for i in range(200))
    st_zomer = cc.ModeState(
        system_mode=_MODE.ZOMER,
        t_out_72h_ring=warm_ring,
    )

    st_slim = mode_controller.apply_manual_mode_selection(st_zomer, _MODE.SLIM, t0)
    assert st_slim.manual_summer_exit_utc == t0

    st_away = mode_controller.apply_manual_mode_selection(
        st_slim, _MODE.AFWEZIG, t0 + 600
    )
    assert st_away.system_mode is _MODE.AFWEZIG
    assert st_away.manual_summer_exit_utc == t0

    st_back = mode_controller.apply_manual_mode_selection(
        st_away, _MODE.SLIM, t0 + 1200
    )
    assert st_back.system_mode is _MODE.SLIM
    assert st_back.manual_summer_exit_utc == t0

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
    assert step_res.mode_state.manual_summer_exit_utc == t0
    assert step_res.reason == "manual_exit_cooldown"


def test_kantoor_floor_piggyback_never_forces_solo_wp_or_frost_latch() -> None:
    """Bundled office piggybacks CV, never forces WP, and never latches frost."""
    options = cc.UserPlannerOptions()
    twin = _make_twin(
        t_air_wk=19.5,
        t_floor_wk=20.0,
        t_air_kt=17.5,
        t_floor_kt=17.8,
        proxies={"werkkamer_1e": 17.5, "slaapkamer": 18.5},
    )
    office_bundled = _target(
        16.5,
        t_comfort_day_c=19.0,
        source=_SRC.SCHEDULE_INACTIVE,
        reason=_RC.SCHEDULE_PREHEAT,
        preheat_bundled_window=True,
        preheat_urgent=False,
    )

    # Planned CV opens FLOOR_PIGGYBACK with internal 19.0 while display stays 16.5.
    demands, live = _default_9(
        demands={_ZK.KANTOOR: office_bundled},
        air={_ZK.WK: 19.0, _ZK.KANTOOR: 17.5},
    )
    planned_res = zone_arbiter.arbitrate(
        demands=demands,
        live_zones=live,
        twin=twin,
        options=options,
        system_mode=_MODE.SLIM,
        wp_cv_planned=True,
        planned_t_sup_c=28,
        t_out_c=2.0,
    )
    office_intent = planned_res.zone_intents[_ZK.KANTOOR]
    assert office_intent.kind is _VK.FLOOR_PIGGYBACK
    assert office_intent.valve_open is True
    assert office_intent.t_set_display_c == 16.5
    assert office_intent.t_set_internal_c == 19.0

    # Without planned CV, bundled office never forces solo WP.
    idle_demands, idle_live = _default_9(
        demands={_ZK.KANTOOR: office_bundled},
        air={_ZK.WK: 19.6, _ZK.KANTOOR: 17.5},
    )
    idle_res = zone_arbiter.arbitrate(
        demands=idle_demands,
        live_zones=idle_live,
        twin=twin,
        options=options,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
    )
    assert idle_res.forced_wp_run is False
    assert idle_res.zone_intents[_ZK.KANTOOR].valve_open is False

    # Solo upper-floor run piggybacks office without latching next-tick FROST_GUARD.
    solo_demands, solo_live = _default_9(
        air={_ZK.WK: 19.5, _ZK.WERKKAMER_1E: 17.0, _ZK.KANTOOR: 15.2},
    )
    solo_res = zone_arbiter.arbitrate(
        demands=solo_demands,
        live_zones=solo_live,
        twin=twin,
        options=options,
        system_mode=_MODE.SLIM,
        wp_cv_planned=False,
        planned_t_sup_c=None,
        t_out_c=2.0,
        office_ac_available=False,
    )
    solo_flags = zone_arbiter.solo_active_zones_from_result(solo_res)
    assert solo_res.zone_intents[_ZK.KANTOOR].kind is _VK.FLOOR_PIGGYBACK
    assert solo_flags[_ZK.WERKKAMER_1E] is True
    assert solo_flags[_ZK.KANTOOR] is False


@pytest.mark.parametrize(
    ("source", "base_setpoint_c"),
    [(_SRC.SCHEDULE_INACTIVE, 16.0), (_SRC.AWAY, 15.5)],
)
def test_office_ac_preheat_holds_maintain_until_schedule_without_boost_leak(
    source: cc.SetpointSource,
    base_setpoint_c: float,
) -> None:
    """`preheat_hold` survives dips, defrost & floor handoff without Boost leak."""
    twin = _make_twin(t_air_kt=17.5, t_floor_kt=17.5)
    exog_kt = [contracts.ExogenousStepInput(t_out_c=2.0, t_down_c=18.5, t_up_c=0.0)] * 8
    next_start = _utc_ts(2026, 1, 19, 8, 0)  # Monday 09:00 CET
    inactive_demand = _target(
        base_setpoint_c,
        t_comfort_day_c=20.0,
        source=source,
        reason=_RC.SCHEDULE_PREHEAT,
        preheat_bundled_window=True,
    )

    def _eval(
        air_c: float,
        *,
        remaining_min: int | None = 15,
        demand: cc.ActiveTarget = inactive_demand,
        floor_heat: bool = False,
        defrosting: bool = False,
        prev: cc.OfficeAcIntent | None = None,
        eval_twin: _SpyTwin | None = twin,
        eval_exog: Sequence[contracts.ExogenousStepInput] = exog_kt,
    ) -> cc.OfficeAcIntent:
        offset_s = 0 if remaining_min is None else remaining_min * 60
        return hybrid_office.evaluate_hybrid_office(
            now_utc=next_start - offset_s,
            kt_demand=demand,
            live_state=_live(_ZK.KANTOOR, t_air_c=air_c),
            floor_heat_available=floor_heat,
            ac_status=hybrid_office.OfficeAcStatus(defrosting=defrosting),
            twin=eval_twin,
            exog_kt=eval_exog,
            next_active_start_utc=None if remaining_min is None else next_start,
            prev_intent=prev,
        )

    def _assert_defrost(
        intent: cc.OfficeAcIntent, expected_mode: cc.OfficeMode, *, floor_valve: bool
    ) -> None:
        assert intent.mode is expected_mode
        assert intent.request_floor_valve is floor_valve
        assert intent.target_temp_c == 20.0
        assert intent.preheat_hold is True
        assert intent.send_command is False
        assert intent.reason is _RC.OFFICE_AC_DEFROST

    def _assert_maintain(intent: cc.OfficeAcIntent, *, heating: bool) -> None:
        assert intent.mode is _OM.AC_MAINTAIN
        assert intent.hvac_mode == ("heat" if heating else "off")
        if heating:
            assert intent.fan_mode == "quiet"
        assert intent.preheat_hold is True

    # Fail-safe guard: missing twin or empty exog returns OFF without raising.
    assert _eval(16.0, eval_twin=None).mode is _OM.OFF
    assert _eval(16.0, eval_exog=()).mode is _OM.OFF

    # Cold preheat, defrost during AC_PREHEAT with floor heat, and recovery.
    preheat = _eval(17.5)
    assert preheat.mode is _OM.AC_PREHEAT
    assert preheat.hvac_mode == "heat"
    assert preheat.fan_mode == "medium"
    assert preheat.target_temp_c == 20.0
    assert preheat.preheat_hold is True
    assert preheat.reason is _RC.OFFICE_AC_PREHEAT

    def_pre = _eval(16.8, floor_heat=True, defrosting=True, prev=preheat)
    _assert_defrost(def_pre, _OM.AC_PREHEAT, floor_valve=True)
    resumed = _eval(16.8, floor_heat=True, prev=def_pre)
    assert resumed.mode is _OM.AC_PREHEAT
    assert resumed.fan_mode == "medium"
    assert resumed.request_floor_valve is True
    assert resumed.preheat_hold is True
    maintain = _eval(19.85, prev=def_pre)
    _assert_maintain(maintain, heating=True)

    # Overshoot + [19.70, 20.50] deadband via `elif in_schedule_preheat_hold:`.
    over = _eval(20.6, prev=maintain)
    _assert_maintain(over, heating=False)
    twin_warm = _make_twin(t_air_kt=19.75, t_floor_kt=19.5)
    lead_warm = cc.estimate_office_ac_preheat_lead_time_min(
        twin=twin_warm, t_air_c=19.75, target_temp_c=20.0, exog_kt=exog_kt
    )
    assert lead_warm < 45
    dead_hold = _eval(19.75, remaining_min=45, prev=over, eval_twin=twin_warm)
    _assert_maintain(dead_hold, heating=False)

    # Heating dip, defrost (with/without floor), post-defrost hold, & floor handoff.
    dip_heat = _eval(19.65, prev=dead_hold)
    _assert_maintain(dip_heat, heating=True)
    def_ac = _eval(19.65, defrosting=True, prev=dip_heat)
    _assert_defrost(def_ac, _OM.AC_MAINTAIN, floor_valve=False)
    def_floor = _eval(19.65, floor_heat=True, defrosting=True, prev=dip_heat)
    _assert_defrost(def_floor, _OM.FLOOR_PIGGYBACK, floor_valve=True)
    after_def = _eval(19.75, prev=def_floor)
    _assert_maintain(after_def, heating=True)
    # Cleared return (`remaining_min=None`) drops preheat_hold even during defrost.
    def_indef = _eval(19.65, remaining_min=None, defrosting=True, prev=dip_heat)
    assert def_indef.target_temp_c == base_setpoint_c
    assert def_indef.preheat_hold is False
    assert _eval(19.65, remaining_min=None, prev=dip_heat).mode is _OM.OFF

    floor_hold = _eval(19.85, floor_heat=True, prev=dead_hold)
    assert floor_hold.mode is _OM.FLOOR_PIGGYBACK
    assert floor_hold.hvac_mode == "off"
    assert floor_hold.request_floor_valve is True
    assert floor_hold.preheat_hold is True
    after_floor = _eval(19.75, prev=floor_hold)
    _assert_maintain(after_floor, heating=True)

    # SCHEDULE_ACTIVE takeover clears preheat_hold; cancelled Boost never leaks it.
    active = _eval(20.1, remaining_min=None, demand=_target(20.0), prev=after_floor)
    assert active.mode is _OM.AC_MAINTAIN
    assert active.preheat_hold is False
    boost = _eval(18.0, remaining_min=None, demand=_target(20.0, source=_SRC.BOOST))
    after_boost = _eval(20.0, remaining_min=60, prev=boost)
    assert after_boost.mode is _OM.OFF
    assert after_boost.preheat_hold is False


def test_arbiter_solo_upper_t_sup_deficit_boost_and_30c_cap() -> None:
    """Upper solo `T_sup` scales up with room deficit and caps at 30 °C."""
    options = cc.UserPlannerOptions()
    for proxy_c, demand, air_c, expected_t_sup in (
        (19.5, _target(16.5, t_comfort_day_c=18.5, preheat_urgent=True), 18.0, 26),
        (19.5, _target(16.5, t_comfort_day_c=18.5, preheat_urgent=True), 17.1, 29),
        (21.0, _target(20.0), 16.0, 30),
    ):
        twin = _make_twin(
            t_air_wk=19.2,
            t_floor_wk=17.5,
            proxies={"werkkamer_1e": proxy_c, "slaapkamer": 18.5, "badkamer": 19.0},
        )
        demands, live = _default_9(
            demands={_ZK.WERKKAMER_1E: demand},
            air={_ZK.WK: 19.2, _ZK.WERKKAMER_1E: air_c},
        )
        res = zone_arbiter.arbitrate(
            demands=demands,
            live_zones=live,
            twin=twin,
            options=options,
            system_mode=_MODE.SLIM,
            wp_cv_planned=False,
            planned_t_sup_c=None,
            t_out_c=-5.0,
        )
        assert res.forced_wp_run is True
        assert res.forced_t_sup_c == expected_t_sup
