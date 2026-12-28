"""Unit tests for mode, forecast bridge, time utils, and schedule projection.

Covers:
1. `mode_controller.py`:
   - 72h rolling outdoor ring, `> 16 °C` / `< 14 °C` summer hysteresis & 30m wk exit.
   - Manual exit from `ZOMER` does NOT bounce back after 60 s (24h cooldown guard).
   - Direct WP cooling (`wp_cooling_active=True`) & `manual_summer_lock` emergency
     unlock at `T_air,wk < 15.0 °C`.
2. `domain/forecast/` (`prices`, `weather`, `solar`, `horizon`) & `time_utils`:
   - `time_utils.parse_ts_utc` (incl. space-separated UTC), quarter alignment &
     midpoints.
   - `prices.parse_jeroen_price_forecast`, `should_poll_price_forecast`, and
     settled-first `resolve_horizon_prices` / `build_horizon_forecast` overlay
     plus closed-loop pre-14:00 CV + DHW planning into tomorrow's valley.
   - Per-source fallback semantics (`ForecastQuality.FALLBACK`,
     `has_live_epex_prices`, `FALLBACK_HORIZON_SLOTS`,
     `FLAT_REF_PRICE_EUR_KWH`, `FALLBACK_OUTDOOR_TEMP_C`) and
     `OptimizationGoal.KWH` flat-price planning with preserved live weather/solar.
   - Exact `solar_period_s=900` vs `3600` (and `300`) Wh->W scaling plus
     Kasten-Czeplak cloud fallback (`c=1 == 0.25x`) & PV geometry.
   - Per-timestamp `weather_anchors` cache merge preserves a 46h cache across
     short updates.
   - 23h spring & 25h autumn EU-DST transitions (incl. `fold=0`/`fold=1` EPEX),
     hourly EPEX ZOH expansion, retry schedule (`13:05/13:30/14:05/15:05`), and
     local wall-clock anchor lookup (`time_utils.next_local_anchor_utc`).
   - Wind unit conversions, 5-tier RH `condition` fallback (`96/92/85/78/70/80`),
     and bounded `±2.5 °C` live outdoor start-anchoring.
   - `project_horizon_exogenous`: time-based screen decay (`7200..10800 s`),
     `BETA_DOWN_1E_LEAK`, `kt` decay, read-only interfloor cache, custom twin PV
     geometry, and `planner_objective.clip_planner_initial_state`.
3. `schedule_projection.py`:
   - `ScheduleContext` -> `ZoneDemand` sum-types (`GlobalStop`, `SensorLockout`,
     `ManualOff`, `ActiveTarget`) across all priority tiers.
   - Strict "Uit is uit" `ManualOff()` (no `< 10 °C` frost; beaten by stale/offline).
   - Active `wk` `BoostOverride` sets `wk_boost_active=True`.
   - `SLIM` (including `KWH` / EPEX fallback) keeps
     `t_warm_anchor_c == t_comfort_day_c` overnight.
   - Unified `AFWEZIG` vacation-return projection (`AWAY` until return,
     `enable_terminal_value`, `find_next_zone_active_start_utc`, and preheat windows).
   - Downward/upward `wk` overrides (`tot 23:00`) without corrupting `t_comfort_day_c`.
   - `werkkamer_1e` unmodeled preheat lead slots & bundled/urgent windows (`120m` flex).
"""

from __future__ import annotations

import datetime
import json
import math
from collections.abc import Sequence
from dataclasses import replace

import pytest

from custom_components.betonbatterij.domain import (
    contracts,
    state_codec,
    time_utils,
    zones,
)
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.control import mode_controller
from custom_components.betonbatterij.domain.forecast import (
    horizon as forecast_horizon,
)
from custom_components.betonbatterij.domain.forecast import (
    prices as forecast_prices,
)
from custom_components.betonbatterij.domain.forecast import (
    solar as forecast_solar,
)
from custom_components.betonbatterij.domain.forecast import (
    weather as forecast_weather,
)
from custom_components.betonbatterij.domain.physics import building
from custom_components.betonbatterij.domain.planner import (
    block_search,
    dhw_planner,
    exogenous_projection,
    planner_objective,
    schedule_projection,
)
from custom_components.betonbatterij.domain.twin import engine as engine_mod
from custom_components.betonbatterij.domain.twin import priors
from tests.conftest import StubTwin
from tests.conftest import utc_ts as _utc_epoch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _local_utc(day: datetime.date, hour: int, minute: int = 0) -> int:
    """Converts an Europe/Amsterdam local wall time to UTC epoch seconds."""
    return time_utils.local_wall_to_utc(day.year, day.month, day.day, hour, minute)


def _quarter_grid_utc(t0_utc: int, n_slots: int) -> tuple[int, ...]:
    """Builds a monotonic 15-minute UTC slot grid starting at `t0_utc`."""
    aligned = time_utils.align_to_quarter_utc(t0_utc)
    return tuple(aligned + idx * time_utils.QUARTER_S for idx in range(n_slots))


def _make_epex_quarters(
    t0_utc: int, n_slots: int, base_price: float = 0.12
) -> dict[int, float]:
    """Builds a contiguous 15-minute EPEX price dictionary."""
    return {
        t0_utc + k * 900: round(base_price + 0.001 * (k % 12), 5)
        for k in range(n_slots)
    }


def _make_weather_anchors(
    t0_utc: int,
    n_hours: int,
    *,
    t_out_c: float = 7.0,
    rh_pct: float | None = 80.0,
    rh_source: cc.RhSource = "forecast",
    v_wind_ms: float = 3.0,
    cloud_cover_frac: float = 0.2,
    condition: str = "partlycloudy",
) -> tuple[cc.WeatherAnchor, ...]:
    """Builds contiguous hourly `WeatherAnchor` tuples starting at `t0_utc`."""
    return tuple(
        cc.WeatherAnchor(
            ts_utc=t0_utc + h * 3600,
            t_out_c=t_out_c,
            v_wind_ms=v_wind_ms,
            rh_pct=rh_pct,
            rh_source=rh_source,
            cloud_cover_frac=cloud_cover_frac,
            condition=condition,
        )
        for h in range(n_hours)
    )


def _make_live_state(
    zone_key: zones.ZoneKey,
    *,
    t_air_c: float | None = 19.0,
    sensor_stale: bool = False,
    manifold_offline: bool = False,
    valve_open: bool = False,
    hvac_off: bool = False,
) -> cc.ZoneLiveState:
    """Builds a `ZoneLiveState` with sensible defaults."""
    return cc.ZoneLiveState(
        zone_key=zone_key,
        t_air_c=t_air_c,
        sensor_stale=sensor_stale,
        manifold_offline=manifold_offline,
        valve_open=valve_open,
        hvac_off=hvac_off,
    )


def _standard_schedules() -> dict[str, cc.WeeklySchedule]:
    """Standard schedules for `wk` (07:00-23:00 daily) and offices (09:00-17:00)."""
    wk_sched = cc.WeeklySchedule(days={d: (cc.TimeBlock(420, 1380),) for d in range(7)})
    office_sched = cc.WeeklySchedule(
        days={d: (cc.TimeBlock(540, 1020),) for d in range(5)}
    )
    return {
        "schedule.woonkamer": wk_sched,
        "schedule.werkkamer_1e_werktijden": office_sched,
        "schedule.kantoor_werktijden": office_sched,
    }


def _make_mode(
    effective: cc.SystemMode = cc.SystemMode.SLIM,
    *,
    configured: cc.SystemMode | None = None,
    cooling_active: bool = False,
) -> cc.EffectiveModeSnapshot:
    """Builds an `EffectiveModeSnapshot` for `ScheduleContext` tests."""
    reason = (
        cc.ReasonCode.WP_COOLING
        if cooling_active
        else cc.ReasonCode.SUMMER
        if effective is cc.SystemMode.ZOMER
        else cc.ReasonCode.AWAY
        if effective is cc.SystemMode.AFWEZIG
        else cc.ReasonCode.EPEX_CHARGING
    )
    return cc.EffectiveModeSnapshot(
        configured_mode=configured or effective,
        effective_mode=effective,
        cooling_active=cooling_active,
        manual_summer_lock=False,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 1. mode_controller.py: Manual Exit Cooldown, 72h Summer Hysteresis & Unlock
# ---------------------------------------------------------------------------


def test_mode_controller_manual_exit_cooldown_and_72h_hysteresis() -> None:
    """Manual exit from Zomer must NOT bounce back after 60 s; 72h >16/<14 °C."""
    opts = cc.UserPlannerOptions()
    t0 = _utc_epoch(2026, 5, 20, 12, 0)

    # Build a 200-sample 72h ring at 17.5 °C (> 16.0 °C enter threshold).
    warm_ring = tuple((t0 - (199 - i) * 900, 17.5) for i in range(200))
    # Ring update prunes old (> 72h) and non-finite entries.
    pruned = mode_controller.update_t_out_72h_ring(
        ((t0 - 80 * 3600, 9.0), (t0 - 900, float("nan")), *warm_ring[:10]),
        t0,
        18.0,
    )
    assert all(ts >= t0 - 72 * 3600 for ts, _ in pruned)
    assert pruned[-1] == (t0, 18.0)

    # Insufficient samples (< 192) -> rolling average is None -> no auto-Zomer.
    avg_short, cnt_short = mode_controller.compute_t_out_72h_average(
        warm_ring[:191], t0
    )
    assert avg_short is None
    assert cnt_short == 191

    # >= 192 samples at 17.5 °C -> SLIM enters ZOMER automatically.
    st_slim = cc.ModeState(system_mode=cc.SystemMode.SLIM, t_out_72h_ring=warm_ring)
    r_enter = mode_controller.evaluate_mode_step(
        st_slim,
        opts,
        wp_cooling_active=False,
        t_air_wk_c=20.0,
        t_set_wk_c=19.5,
        now_utc=t0,
    )
    assert r_enter.mode_state.system_mode is cc.SystemMode.ZOMER
    assert r_enter.mode_state.manual_summer_lock is False
    assert r_enter.reason == "t_out_72h_above_enter"

    # User manually exits ZOMER -> SLIM while T_out_72h is still 17.5 °C.
    st_after_exit = mode_controller.apply_manual_mode_selection(
        r_enter.mode_state, cc.SystemMode.SLIM, t0 + 10
    )
    assert st_after_exit.system_mode is cc.SystemMode.SLIM
    assert st_after_exit.manual_summer_exit_utc == t0 + 10

    # 60 seconds later (and 12 hours later): MUST stay in SLIM, NOT bounce to ZOMER!
    for delta_s in (60, 3600, 12 * 3600):
        t_check = t0 + 10 + delta_s
        ring_now = mode_controller.update_t_out_72h_ring(warm_ring, t_check, 17.5)
        res = mode_controller.evaluate_mode_step(
            replace(st_after_exit, t_out_72h_ring=ring_now),
            opts,
            wp_cooling_active=False,
            t_air_wk_c=20.0,
            t_set_wk_c=19.5,
            now_utc=t_check,
        )
        assert res.mode_state.system_mode is cc.SystemMode.SLIM
        assert res.mode_state.manual_summer_exit_utc == t0 + 10
        assert res.reason == "manual_exit_cooldown"

    # After 24h cooldown expires while still > 16 °C -> auto-Zomer may re-engage.
    t_after_24h = t0 + 10 + mode_controller.MANUAL_SUMMER_EXIT_COOLDOWN_S
    ring_24h = tuple((t_after_24h - (199 - i) * 900, 17.5) for i in range(200))
    res_24h = mode_controller.evaluate_mode_step(
        replace(st_after_exit, t_out_72h_ring=ring_24h),
        opts,
        wp_cooling_active=False,
        t_air_wk_c=20.0,
        t_set_wk_c=19.5,
        now_utc=t_after_24h,
    )
    assert res_24h.mode_state.system_mode is cc.SystemMode.ZOMER
    assert res_24h.reason == "t_out_72h_above_enter"

    # Deadband (15.0 °C between 14 and 16 °C): holds ZOMER; < 14.0 °C exits to SLIM.
    mid_ring = tuple((t0 - (199 - i) * 900, 15.0) for i in range(200))
    cool_ring = tuple((t0 - (199 - i) * 900, 13.5) for i in range(200))
    st_zomer = cc.ModeState(
        system_mode=cc.SystemMode.ZOMER,
        t_out_72h_ring=mid_ring,
    )
    r_hold = mode_controller.evaluate_mode_step(
        st_zomer,
        opts,
        wp_cooling_active=False,
        t_air_wk_c=19.5,
        t_set_wk_c=19.5,
        now_utc=t0,
    )
    assert r_hold.mode_state.system_mode is cc.SystemMode.ZOMER
    assert r_hold.reason == "summer_hold"

    # 30-min continuous wk deficit (> 0.8 °C below target) exits auto-Zomer to SLIM.
    r_def = mode_controller.evaluate_mode_step(
        st_zomer,
        opts,
        wp_cooling_active=False,
        t_air_wk_c=18.5,
        t_set_wk_c=19.5,
        now_utc=t0,
        wk_cold_streak_s=1740,
        dt_s=60,
    )
    assert r_def.mode_state.system_mode is cc.SystemMode.SLIM
    assert r_def.mode_state.previous_non_away_mode is cc.SystemMode.SLIM
    assert r_def.reason == "wk_deficit_30m"
    assert r_def.mode_state.manual_summer_exit_utc == t0

    # Rolling mean < 14.0 °C exits auto-Zomer cleanly back to SLIM.
    r_cool = mode_controller.evaluate_mode_step(
        replace(st_zomer, t_out_72h_ring=cool_ring),
        opts,
        wp_cooling_active=False,
        t_air_wk_c=19.5,
        t_set_wk_c=19.5,
        now_utc=t0,
    )
    assert r_cool.mode_state.system_mode is cc.SystemMode.SLIM
    assert r_cool.mode_state.previous_non_away_mode is cc.SystemMode.SLIM
    assert r_cool.reason == "t_out_72h_below_exit"


def test_mode_controller_wp_cooling_direct_and_manual_lock_emergency_unlock() -> None:
    """Verifies direct WP Cool -> Zomer, manual lock hold & `< 15 °C` unlock."""
    opts = cc.UserPlannerOptions()
    t0 = _utc_epoch(2026, 6, 15, 14, 0)
    cool_ring = tuple((t0 - (199 - i) * 900, 12.0) for i in range(200))

    # Active WP cooling forces ZOMER immediately even on empty/cold ring.
    st_slim = cc.ModeState(system_mode=cc.SystemMode.SLIM, t_out_72h_ring=cool_ring)
    r_wp_cool = mode_controller.evaluate_mode_step(
        st_slim,
        opts,
        wp_cooling_active=True,
        t_air_wk_c=23.0,
        t_set_wk_c=19.5,
        now_utc=t0,
    )
    assert r_wp_cool.mode_state.system_mode is cc.SystemMode.ZOMER
    assert r_wp_cool.reason == "wp_cooling"

    eff_cool = mode_controller.resolve_effective_mode(st_slim, wp_cooling_active=True)
    assert eff_cool.effective_mode is cc.SystemMode.ZOMER
    assert eff_cool.cooling_active is True
    assert eff_cool.reason is cc.ReasonCode.WP_COOLING

    # Manual ZOMER selection sets `manual_summer_lock=True`, resisting < 14 °C exit.
    st_locked = mode_controller.apply_manual_mode_selection(
        st_slim, cc.SystemMode.ZOMER, t0
    )
    assert st_locked.manual_summer_lock is True
    r_locked = mode_controller.evaluate_mode_step(
        st_locked,
        opts,
        wp_cooling_active=False,
        t_air_wk_c=16.0,
        t_set_wk_c=19.5,
        now_utc=t0 + 60,
        wk_cold_streak_s=3600,
    )
    assert r_locked.mode_state.system_mode is cc.SystemMode.ZOMER
    assert r_locked.mode_state.manual_summer_lock is True
    assert r_locked.reason == "manual_summer_lock"

    # Emergency unlock: T_air,wk < 15.0 °C breaks manual_summer_lock immediately!
    r_emerg = mode_controller.evaluate_mode_step(
        st_locked,
        opts,
        wp_cooling_active=False,
        t_air_wk_c=14.8,
        t_set_wk_c=19.5,
        now_utc=t0 + 120,
    )
    assert r_emerg.mode_state.system_mode is cc.SystemMode.SLIM
    assert r_emerg.mode_state.manual_summer_lock is False
    assert r_emerg.reason == "wk_emergency_unlock"
    assert r_emerg.mode_state.manual_summer_exit_utc == t0 + 120

    # AFWEZIG is unaffected by summer logic; resolve_effective_mode maps all 3 modes.
    st_away = mode_controller.apply_manual_mode_selection(
        st_slim, cc.SystemMode.AFWEZIG, t0
    )
    assert st_away.away_started_utc == t0
    assert (
        mode_controller.evaluate_mode_step(
            st_away,
            opts,
            wp_cooling_active=True,
            t_air_wk_c=22.0,
            t_set_wk_c=15.5,
            now_utc=t0 + 60,
        ).mode_state.system_mode
        is cc.SystemMode.AFWEZIG
    )
    eff_slim = mode_controller.resolve_effective_mode(st_slim)
    assert eff_slim.configured_mode is cc.SystemMode.SLIM
    assert eff_slim.effective_mode is cc.SystemMode.SLIM
    assert eff_slim.reason is cc.ReasonCode.EPEX_CHARGING
    eff_away = mode_controller.resolve_effective_mode(st_away)
    assert eff_away.effective_mode is cc.SystemMode.AFWEZIG
    assert eff_away.reason is cc.ReasonCode.AWAY
    eff_zomer = mode_controller.resolve_effective_mode(st_locked)
    assert eff_zomer.effective_mode is cc.SystemMode.ZOMER
    assert eff_zomer.manual_summer_lock is True
    assert eff_zomer.reason is cc.ReasonCode.SUMMER


def test_mode_controller_persisted_manual_summer_exit_survives_restart() -> None:
    """Manual exit cooldown persists via runtime `ModeState` across restarts."""
    opts = cc.UserPlannerOptions()
    t0 = _utc_epoch(2026, 5, 22, 12, 0)
    warm_ring = tuple((t0 - (199 - i) * 900, 17.8) for i in range(200))
    st_zomer = cc.ModeState(
        system_mode=cc.SystemMode.ZOMER,
        t_out_72h_ring=warm_ring,
    )

    st_exited = mode_controller.apply_manual_mode_selection(
        st_zomer, cc.SystemMode.SLIM, t0
    )
    assert st_exited.manual_summer_exit_utc == t0

    # Round-trip through RuntimePersistenceState JSON (simulating HA restart).
    rt_before = cc.RuntimePersistenceState(active_control=True, mode=st_exited)
    payload = json.loads(json.dumps(rt_before.to_dict(), allow_nan=False))
    rt_after = state_codec.decode_runtime_state(payload)
    assert rt_after.mode.manual_summer_exit_utc == t0

    # Evaluate relying on persisted ModeState.
    t_check = t0 + 3600
    ring_later = mode_controller.update_t_out_72h_ring(
        rt_after.mode.t_out_72h_ring, t_check, 18.0
    )
    res_hold = mode_controller.evaluate_mode_step(
        replace(rt_after.mode, t_out_72h_ring=ring_later),
        opts,
        wp_cooling_active=False,
        t_air_wk_c=20.0,
        t_set_wk_c=19.5,
        now_utc=t_check,
    )
    assert res_hold.mode_state.system_mode is cc.SystemMode.SLIM
    assert res_hold.mode_state.manual_summer_exit_utc == t0
    assert res_hold.reason == "manual_exit_cooldown"

    # After 24 h cooldown expires, persisted guard clears and auto-summer engages.
    t_exp = t0 + mode_controller.MANUAL_SUMMER_EXIT_COOLDOWN_S
    ring_exp = tuple((t_exp - (199 - i) * 900, 18.0) for i in range(200))
    res_exp = mode_controller.evaluate_mode_step(
        replace(res_hold.mode_state, t_out_72h_ring=ring_exp),
        opts,
        wp_cooling_active=False,
        t_air_wk_c=20.0,
        t_set_wk_c=19.5,
        now_utc=t_exp,
    )
    assert res_exp.mode_state.system_mode is cc.SystemMode.ZOMER
    assert res_exp.mode_state.manual_summer_exit_utc is None
    assert res_exp.reason == "t_out_72h_above_enter"


# ---------------------------------------------------------------------------
# 2. domain/forecast/ & time_utils: Fallbacks, Solar, Cache, DST & Exog
# ---------------------------------------------------------------------------


def test_forecast_bridge_per_source_fallbacks_and_kwh_goal() -> None:
    """Per-source EPEX/weather fallbacks & `OptimizationGoal.KWH` semantics."""
    assert forecast_horizon.FALLBACK_HORIZON_SLOTS == 96
    assert forecast_prices.FLAT_REF_PRICE_EUR_KWH == 0.10
    assert forecast_weather.FALLBACK_OUTDOOR_TEMP_C == 8.0

    t0 = _utc_epoch(2026, 2, 10, 12, 0)  # Midday UTC
    weather_12h = tuple(
        cc.WeatherAnchor(
            ts_utc=t0 + h * 3600,
            t_out_c=3.0 + 0.5 * h,
            v_wind_ms=3.0,
            rh_pct=78.0,
            rh_source="forecast",
            cloud_cover_frac=0.2,
            condition="partlycloudy",
        )
        for h in range(13)
    )
    solar_live = {t0 + k * 900: 250.0 for k in range(8)}

    # 1. EPEX outage (0 and 3 < 4 slots) + live weather/solar -> FALLBACK,
    #    flat 0.10 €/kWh, has_live_epex_prices=False, live weather & solar preserved.
    cache_no_epex = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={},
        weather_anchors=weather_12h,
        weather_fetched_utc=t0,
        solar_wh_by_ts=solar_live,
        solar_period_s=900,
        solar_fetched_utc=t0,
    )
    hf_no_epex = forecast_horizon.build_horizon_forecast(
        cache_no_epex, now_utc=t0 + 217, t_out_live_c=2.0
    )
    assert hf_no_epex.t0_utc == t0
    assert len(hf_no_epex.slots) == 52  # 12h anchors + 45m tail ZOH
    assert hf_no_epex.quality is cc.ForecastQuality.FALLBACK
    assert hf_no_epex.has_live_epex_prices is False
    assert all(
        s.p_kaal_eur_kwh == pytest.approx(forecast_prices.FLAT_REF_PRICE_EUR_KWH)
        for s in hf_no_epex.slots
    )
    assert hf_no_epex.slots[0].t_out_c == pytest.approx(2.0)  # live start-anchor
    assert hf_no_epex.slots[4].t_out_c == pytest.approx(3.5625)  # live interpolated
    assert hf_no_epex.slots[48].t_out_c == pytest.approx(9.0)  # live 12h anchor
    assert hf_no_epex.slots[0].solar_source == "forecast_solar"
    assert hf_no_epex.slots[0].p_pv_forecast_w == pytest.approx(1000.0)

    hf_3 = forecast_horizon.build_horizon_forecast(
        replace(cache_no_epex, epex_prices_eur_kwh=_make_epex_quarters(t0, 3)),
        now_utc=t0,
    )
    assert hf_3.quality is cc.ForecastQuality.FALLBACK
    assert hf_3.has_live_epex_prices is False
    assert all(s.p_kaal_eur_kwh == pytest.approx(0.10) for s in hf_3.slots)

    # 2. Live EPEX + weather outage (expired > 24h or missing at midday) -> FALLBACK,
    #    live EPEX preserved, flat temp, and zero fabricated midday PV.
    epex_48 = _make_epex_quarters(t0, 48, base_price=0.14)
    cache_exp = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh=epex_48,
        epex_fetched_utc=t0,
        weather_anchors=weather_12h,
        weather_fetched_utc=t0 - 25 * 3600,
    )
    hf_exp = forecast_horizon.build_horizon_forecast(
        cache_exp, now_utc=t0, t_out_live_c=None
    )
    assert len(hf_exp.slots) == 48
    assert hf_exp.quality is cc.ForecastQuality.FALLBACK
    assert hf_exp.has_live_epex_prices is True
    for k, slot in enumerate(hf_exp.slots):
        assert slot.p_kaal_eur_kwh == pytest.approx(epex_48[t0 + k * 900])
        assert slot.t_out_c == pytest.approx(forecast_weather.FALLBACK_OUTDOOR_TEMP_C)
    assert all(s.p_pv_forecast_w == 0.0 for s in hf_exp.slots)

    hf_no_weather = forecast_horizon.build_horizon_forecast(
        cc.ForecastCacheSnapshot(epex_prices_eur_kwh=epex_48, epex_fetched_utc=t0),
        now_utc=t0,
        t_out_live_c=4.5,
    )
    assert len(hf_no_weather.slots) == 48
    assert hf_no_weather.quality is cc.ForecastQuality.FALLBACK
    assert hf_no_weather.has_live_epex_prices is True
    assert hf_no_weather.slots[0].p_kaal_eur_kwh == pytest.approx(epex_48[t0])
    assert all(s.t_out_c == pytest.approx(4.5) for s in hf_no_weather.slots)
    assert all(s.p_pv_forecast_w == 0.0 for s in hf_no_weather.slots)
    assert forecast_solar.kasten_czeplak_pv_fallback_w(t0, 0.0, pv_peak_kwp=0.0) == 0.0

    # 3. Both EPEX & weather outage -> 96-slot FALLBACK horizon.
    hf_both = forecast_horizon.build_horizon_forecast(
        cc.ForecastCacheSnapshot(), now_utc=t0, t_out_live_c=None
    )
    assert len(hf_both.slots) == forecast_horizon.FALLBACK_HORIZON_SLOTS == 96
    assert hf_both.quality is cc.ForecastQuality.FALLBACK
    assert hf_both.has_live_epex_prices is False
    assert all(s.p_kaal_eur_kwh == pytest.approx(0.10) for s in hf_both.slots)
    assert all(
        s.t_out_c == pytest.approx(forecast_weather.FALLBACK_OUTDOOR_TEMP_C)
        for s in hf_both.slots
    )

    # 4. OptimizationGoal.KWH + live weather -> FULL (or SHORT_HORIZON), flat 0.10,
    #    has_live_epex_prices=False, live weather & solar preserved.
    hf_kwh_full = forecast_horizon.build_horizon_forecast(
        cache_no_epex, now_utc=t0, optimization_goal=cc.OptimizationGoal.KWH
    )
    assert len(hf_kwh_full.slots) == 52
    assert hf_kwh_full.quality is cc.ForecastQuality.FULL
    assert hf_kwh_full.has_live_epex_prices is False
    assert all(s.p_kaal_eur_kwh == pytest.approx(0.10) for s in hf_kwh_full.slots)
    assert hf_kwh_full.slots[48].t_out_c == pytest.approx(9.0)
    assert hf_kwh_full.slots[0].p_pv_forecast_w == pytest.approx(1000.0)

    hf_kwh_short = forecast_horizon.build_horizon_forecast(
        cc.ForecastCacheSnapshot(
            epex_prices_eur_kwh=epex_48,
            weather_anchors=_make_weather_anchors(t0, 4, t_out_c=6.0),
            weather_fetched_utc=t0,
        ),
        now_utc=t0,
        optimization_goal=cc.OptimizationGoal.KWH,
    )
    assert hf_kwh_short.quality is cc.ForecastQuality.SHORT_HORIZON
    assert hf_kwh_short.has_live_epex_prices is False
    assert len(hf_kwh_short.slots) < cc.HORIZON_NOMINAL_MIN_SLOTS
    assert all(s.p_kaal_eur_kwh == pytest.approx(0.10) for s in hf_kwh_short.slots)

    # 5. OptimizationGoal.KWH + weather outage -> 96-slot FALLBACK horizon.
    hf_kwh_out = forecast_horizon.build_horizon_forecast(
        cache_exp,
        now_utc=t0,
        optimization_goal=cc.OptimizationGoal.KWH,
        t_out_live_c=5.0,
    )
    assert len(hf_kwh_out.slots) == 96
    assert hf_kwh_out.quality is cc.ForecastQuality.FALLBACK
    assert hf_kwh_out.has_live_epex_prices is False
    assert all(s.p_kaal_eur_kwh == pytest.approx(0.10) for s in hf_kwh_out.slots)
    assert all(s.t_out_c == pytest.approx(5.0) for s in hf_kwh_out.slots)

    # 6. Live EPEX bounds: 4 slots -> SHORT_HORIZON; 160 slots -> capped 144 FULL.
    hf_4 = forecast_horizon.build_horizon_forecast(
        replace(cache_no_epex, epex_prices_eur_kwh=_make_epex_quarters(t0, 4)),
        now_utc=t0,
    )
    assert len(hf_4.slots) == 4
    assert hf_4.quality is cc.ForecastQuality.SHORT_HORIZON
    assert hf_4.has_live_epex_prices is True

    hf_full = forecast_horizon.build_horizon_forecast(
        cc.ForecastCacheSnapshot(
            epex_prices_eur_kwh=_make_epex_quarters(t0, 160),
            epex_fetched_utc=t0,
            weather_anchors=_make_weather_anchors(t0, 45, rh_pct=75.0),
            weather_fetched_utc=t0,
            solar_wh_by_ts={t0 + h * 3600: 100.0 for h in range(45)},
            solar_period_s=3600,
            solar_fetched_utc=t0,
        ),
        now_utc=t0,
    )
    assert len(hf_full.slots) == 144
    assert hf_full.quality is cc.ForecastQuality.FULL
    assert hf_full.has_live_epex_prices is True


def test_forecast_bridge_solar_period_scaling_and_cloud_fallback() -> None:
    """Exact Wh->W scaling for `solar_period_s=900`, `3600`, `300` & clouds."""
    # Vernal equinox sunrise hour 2026-03-20 06:00-07:00 UTC.
    t_sunrise = _utc_epoch(2026, 3, 20, 6, 0)
    epex = _make_epex_quarters(t_sunrise, 8)
    weather = _make_weather_anchors(
        t_sunrise, 3, cloud_cover_frac=0.0, condition="sunny"
    )

    # 1. solar_period_s=900 (15-min Wh buckets): 250 Wh in 15 min == 1000.0 W exact!
    cache_900 = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh=epex,
        weather_anchors=weather,
        weather_fetched_utc=t_sunrise,
        solar_wh_by_ts={t_sunrise + k * 900: 250.0 for k in range(8)},
        solar_period_s=900,
        solar_fetched_utc=t_sunrise,
    )
    hf_900 = forecast_horizon.build_horizon_forecast(cache_900, now_utc=t_sunrise)
    for k in range(4):
        assert hf_900.slots[k].solar_source == "forecast_solar"
        assert hf_900.slots[k].p_pv_forecast_w == pytest.approx(1000.0, abs=1e-9)

    # 2. solar_period_s=3600 (1h Wh bucket): 1000 Wh across 4 rising sunrise quarters
    #    conserves exact energy (mean == 1000 W) with 0 < P0 < P1 < P2 < P3!
    cache_3600 = replace(
        cache_900,
        solar_wh_by_ts={t_sunrise: 1000.0, t_sunrise + 3600: 2000.0},
        solar_period_s=3600,
    )
    hf_3600 = forecast_horizon.build_horizon_forecast(cache_3600, now_utc=t_sunrise)
    p0, p1, p2, p3 = (hf_3600.slots[k].p_pv_forecast_w for k in range(4))
    assert 0.25 * (p0 + p1 + p2 + p3) == pytest.approx(1000.0, abs=1e-6)
    assert 0.0 < p0 < p1 < p2 < p3

    # 3. solar_period_s=300 (5-min Wh buckets): 3 x 50 Wh = 150 Wh/quarter -> 600 W!
    cache_300 = replace(
        cache_900,
        solar_wh_by_ts={t_sunrise + i * 300: 50.0 for i in range(12)},
        solar_period_s=300,
    )
    hf_300 = forecast_horizon.build_horizon_forecast(cache_300, now_utc=t_sunrise)
    assert hf_300.slots[0].p_pv_forecast_w == pytest.approx(600.0, abs=1e-9)

    # 4. Empty solar -> Kasten-Czeplak cloud fallback (c=1.0 == 0.25x clear sky).
    noon = _utc_epoch(2026, 3, 20, 12, 0)
    p_clear = forecast_solar.kasten_czeplak_pv_fallback_w(noon + 450, 0.0)
    p_overcast = forecast_solar.kasten_czeplak_pv_fallback_w(noon + 450, 1.0)
    p_custom = forecast_solar.kasten_czeplak_pv_fallback_w(
        noon + 450, 0.0, pv_peak_kwp=5.5, pv_tilt_deg=38.0, pv_azimuth_deg=180.0
    )
    assert p_clear > 1000.0
    assert p_overcast == pytest.approx(0.25 * p_clear, rel=1e-9)
    assert p_custom != pytest.approx(p_clear, rel=1e-3)


def test_forecast_bridge_timestamp_cache_merge_preserves_46h_weather() -> None:
    """Short weather update merges by `ts_utc` without wiping 46h cache."""
    t0 = _utc_epoch(2026, 2, 10, 12, 0)
    anchors_48h = _make_weather_anchors(t0, 48, t_out_c=6.0)
    old_ts = t0 - 7200

    cache_1 = forecast_horizon.merge_forecast_cache(
        None,
        now_utc=t0,
        new_epex={old_ts: 0.99, **_make_epex_quarters(t0, 12)},
        new_weather_anchors=(
            cc.WeatherAnchor(old_ts, 1.0, 2.0, 80.0, "forecast", 0.5),
            *anchors_48h,
        ),
        new_solar_wh={old_ts: 100.0, t0: 250.0},
        solar_period_s=900,
    )
    assert old_ts not in cache_1.epex_prices_eur_kwh
    assert old_ts not in cache_1.solar_wh_by_ts
    assert len(cache_1.weather_anchors) == 48

    # Short 4-hour weather update + EnergyZero outage (`new_epex=None`).
    short_4h = _make_weather_anchors(t0 + 3600, 4, t_out_c=9.5)
    cache_2 = forecast_horizon.merge_forecast_cache(
        cache_1,
        now_utc=t0 + 900,
        new_epex=None,
        new_weather_anchors=short_4h,
    )
    # Full 48h horizon preserved; overlapping 4 hours updated to 9.5 °C!
    assert len(cache_2.weather_anchors) == 48
    by_ts = {a.ts_utc: a for a in cache_2.weather_anchors}
    assert by_ts[t0].t_out_c == pytest.approx(6.0)
    assert by_ts[t0 + 3600].t_out_c == pytest.approx(9.5)
    assert by_ts[t0 + 4 * 3600].t_out_c == pytest.approx(9.5)
    assert by_ts[t0 + 47 * 3600].t_out_c == pytest.approx(6.0)
    # Cached EPEX survives EnergyZero outage untouched.
    assert len(cache_2.epex_prices_eur_kwh) == 12
    assert cache_2.epex_fetched_utc == t0
    assert cache_2.weather_fetched_utc == t0 + 900

    # Changing `solar_period_s` replaces old buckets cleanly (no mixed-period bug).
    cache_3 = forecast_horizon.merge_forecast_cache(
        cache_2,
        now_utc=t0 + 1800,
        new_solar_wh={t0 + 3600: 1200.0},
        solar_period_s=3600,
    )
    assert cache_3.solar_period_s == 3600
    assert cache_3.solar_wh_by_ts == {t0 + 3600: 1200.0}


def test_forecast_bridge_eu_dst_23h_25h_hourly_epex_retry_and_anchors() -> None:
    """Verifies 23h/25h EU-DST, hourly EPEX expansion, polling, and wall anchors."""
    # Spring DST 2026-03-29 (23h = 92 quarters) & Autumn DST 2026-10-25 (25h = 100).
    spr_start = _utc_epoch(2026, 3, 28, 23, 0)
    spr_end = _utc_epoch(2026, 3, 29, 22, 0)
    assert (spr_end - spr_start) // 900 == 92
    spr_grid = _quarter_grid_utc(spr_start, 92)
    assert len(spr_grid) == 92
    assert all(time_utils.utc_to_local_dt(ts).hour != 2 for ts in spr_grid)

    aut_start = _utc_epoch(2026, 10, 24, 22, 0)
    aut_end = _utc_epoch(2026, 10, 25, 23, 0)
    assert (aut_end - aut_start) // 900 == 100
    aut_grid = _quarter_grid_utc(aut_start, 100)
    ts_f0 = _utc_epoch(2026, 10, 25, 0, 15)  # 02:15 CEST (fold=0)
    ts_f1 = _utc_epoch(2026, 10, 25, 1, 15)  # 02:15 CET  (fold=1)
    aut_epex = {ts: 0.08 for ts in aut_grid}
    aut_epex[ts_f0] = 0.111
    aut_epex[ts_f1] = 0.222
    hf_aut = forecast_horizon.build_horizon_forecast(
        cc.ForecastCacheSnapshot(
            epex_prices_eur_kwh=aut_epex,
            weather_anchors=_make_weather_anchors(aut_start, 26),
            weather_fetched_utc=aut_start,
        ),
        now_utc=aut_start,
    )
    assert len(hf_aut.slots) == 100
    aut_by_ts = {s.ts_utc: s for s in hf_aut.slots}
    assert aut_by_ts[ts_f0].p_kaal_eur_kwh == pytest.approx(0.111)
    assert aut_by_ts[ts_f1].p_kaal_eur_kwh == pytest.approx(0.222)

    # Hourly EPEX ZOH expansion -> 96 quarters, no double-expansion on re-merge.
    t0 = _utc_epoch(2026, 2, 10, 0, 0)
    hourly_epex = {t0 + h * 3600: round(0.08 + 0.01 * h, 4) for h in range(24)}
    c_hr = forecast_horizon.merge_forecast_cache(
        None,
        now_utc=t0,
        new_epex=hourly_epex,
        new_weather_anchors=_make_weather_anchors(t0, 25),
        new_solar_wh={t0 + h * 3600: 0.0 for h in range(25)},
    )
    assert c_hr.epex_resolution == "hour_expanded"
    assert len(c_hr.epex_prices_eur_kwh) == 96
    hf_hr = forecast_horizon.build_horizon_forecast(c_hr, now_utc=t0)
    assert hf_hr.epex_resolution == "hour_expanded"
    assert hf_hr.quality is cc.ForecastQuality.FULL
    assert hf_hr.slots[5].p_kaal_eur_kwh == pytest.approx(0.09)

    # Retry schedule 13:05 / 13:30 / 14:05 / 15:05 + 12h normal refresh + 00:00 skip.
    day = datetime.date(2026, 2, 10)
    fetched = _local_utc(day, 12, 0)
    assert (
        forecast_prices.should_poll_epex(
            _local_utc(day, 13, 4), fetched, covers_tomorrow=False
        )
        is False
    )
    for h, m in ((13, 5), (13, 30), (14, 5), (15, 5)):
        trig = _local_utc(day, h, m)
        assert (
            forecast_prices.should_poll_epex(trig, fetched, covers_tomorrow=False)
            is True
        )
        fetched = trig
        assert (
            forecast_prices.should_poll_epex(trig + 300, fetched, covers_tomorrow=False)
            is False
        )
    today_23 = _local_utc(day, 23, 0)
    tmrw_23 = _local_utc(day + datetime.timedelta(days=1), 23, 0)
    assert forecast_prices.epex_covers_today({today_23 - 900: 0.1}, fetched) is False
    assert forecast_prices.epex_covers_today({today_23: 0.1}, fetched) is True
    assert forecast_prices.epex_covers_tomorrow({tmrw_23 - 900: 0.1}, fetched) is False
    assert forecast_prices.epex_covers_tomorrow({tmrw_23: 0.1}, fetched) is True
    next_day = day + datetime.timedelta(days=1)
    assert (
        forecast_prices.should_poll_epex(
            _local_utc(next_day, 3, 4), fetched, covers_tomorrow=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_epex(
            _local_utc(next_day, 3, 5), fetched, covers_tomorrow=True
        )
        is True
    )
    assert (
        forecast_prices.should_poll_epex(
            _local_utc(next_day, 0, 0),
            fetched,
            covers_tomorrow=False,
            covers_today=True,
        )
        is False
    )
    assert (
        forecast_prices.should_poll_epex(
            _local_utc(next_day, 0, 0),
            fetched,
            covers_tomorrow=False,
            covers_today=False,
        )
        is True
    )

    # Local wall-clock anchor lookup (daily 13:00 and Sunday 14:00).
    wed = datetime.date(2026, 2, 11)
    assert time_utils.next_local_anchor_utc(
        _local_utc(wed, 10, 0), 13, time_utils.DEFAULT_TZ_NAME
    ) == _local_utc(wed, 13, 0)
    assert time_utils.next_local_anchor_utc(
        _local_utc(wed, 13, 15), 13, time_utils.DEFAULT_TZ_NAME
    ) == _local_utc(datetime.date(2026, 2, 12), 13, 0)
    assert time_utils.next_local_anchor_utc(
        _local_utc(wed, 10, 0), 14, time_utils.DEFAULT_TZ_NAME, weekday=6
    ) == _local_utc(datetime.date(2026, 2, 15), 14, 0)


def test_forecast_bridge_wind_5tier_rh_fallback_and_start_anchor() -> None:
    """Verifies wind conversions, 5-tier RH fallback & bounded ±2.5 °C anchor."""
    assert forecast_weather.convert_wind_speed_to_ms(36.0, "km/h") == pytest.approx(
        10.0
    )
    assert forecast_weather.convert_wind_speed_to_ms(10.0, "mph") == pytest.approx(
        4.4704
    )
    assert forecast_weather.convert_wind_speed_to_ms(10.0, "kn") == pytest.approx(
        5.14444
    )
    assert forecast_weather.convert_wind_speed_to_ms(12.0, "unknown") == pytest.approx(
        3.0
    )

    t0 = _utc_epoch(2026, 1, 15, 6, 0)
    conds = ("fog", "rainy", "cloudy", "partlycloudy", "sunny", "windy")
    exp_rh = (96.0, 92.0, 85.0, 78.0, 70.0, 80.0)
    exp_src = (
        "condition_fallback",
        "condition_fallback",
        "condition_fallback",
        "condition_fallback",
        "condition_fallback",
        "default",
    )
    anchors = [
        forecast_weather.parse_weather_anchor(
            {
                "ts_utc": t0 + h * 3600,
                "temperature": 4.0,
                "wind_speed": 36.0,
                "condition": cond,
            },
            wind_unit="km/h",
        )
        for h, cond in enumerate(conds)
    ]
    anchors.append(
        forecast_weather.parse_weather_anchor(
            {
                "ts_utc": t0 + 6 * 3600,
                "temperature": 4.0,
                "humidity": 63.5,
                "wind_speed": 36.0,
                "condition": "fog",
            },
            wind_unit="km/h",
        )
    )
    clean_anchors = tuple(a for a in anchors if a is not None)
    assert len(clean_anchors) == 7

    hf = forecast_horizon.build_horizon_forecast(
        cc.ForecastCacheSnapshot(
            epex_prices_eur_kwh=_make_epex_quarters(t0, 28),
            weather_anchors=clean_anchors,
            weather_fetched_utc=t0,
        ),
        now_utc=t0,
        t_out_live_c=8.0,  # +4.0 °C above 4.0 -> clamped to +2.5 °C
    )
    for h in range(6):
        slot = hf.slots[h * 4]
        assert slot.v_wind_ms == pytest.approx(10.0)
        assert slot.rh_out_pct == pytest.approx(exp_rh[h])
        assert slot.rh_source == exp_src[h]
    assert hf.slots[6 * 4].rh_out_pct == pytest.approx(63.5)
    assert hf.slots[6 * 4].rh_source == "forecast"

    # Linear start-anchor decay: 1.00, 0.75, 0.50, 0.25, 0.00.
    for k, frac in enumerate((1.0, 0.75, 0.5, 0.25, 0.0)):
        assert hf.slots[k].t_out_c == pytest.approx(4.0 + 2.5 * frac)


def test_project_horizon_exogenous_screen_decay_7200_10800s_and_clip_d_init() -> None:
    """Verifies screen decay 7200..10800 s, leaks, cache & clip_planner_initial."""
    # Direct time-based screen decay: hold 0..7200 s, linear 7200..10800 s.
    assert exogenous_projection.project_screen_position(
        0.0, 0.0, 10.0
    ) == pytest.approx(0.0)
    assert exogenous_projection.project_screen_position(
        7200.0, 0.0, 10.0
    ) == pytest.approx(0.0)
    assert exogenous_projection.project_screen_position(
        8100.0, 0.0, 10.0
    ) == pytest.approx(25.0)
    assert exogenous_projection.project_screen_position(
        9000.0, 0.0, 10.0
    ) == pytest.approx(50.0)
    assert exogenous_projection.project_screen_position(
        9900.0, 0.0, 10.0
    ) == pytest.approx(75.0)
    assert exogenous_projection.project_screen_position(
        10800.0, 0.0, 10.0
    ) == pytest.approx(100.0)
    # Warm season (T_out >= 16 °C): stays closed across full horizon.
    assert exogenous_projection.project_screen_position(
        14400.0, 0.0, 20.0
    ) == pytest.approx(0.0)

    t0 = _utc_epoch(2026, 3, 20, 9, 0)
    slots_cool = tuple(
        cc.ForecastSlot(
            t0 + k * 900,
            0.10,
            10.0,
            3.0,
            75.0,
            "forecast",
            4000.0,
            "forecast_solar",
            0.1,
        )
        for k in range(14)
    )
    slots_warm = tuple(replace(s, t_out_c=20.0) for s in slots_cool)
    hf_cool = cc.HorizonForecast(
        t0_utc=t0,
        slots=slots_cool,
        quality=cc.ForecastQuality.FULL,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=True,
    )
    hf_warm = replace(hf_cool, slots=slots_warm)

    twin = StubTwin(
        interfloor_cache={"slaapkamer": (17.2, _utc_epoch(2026, 3, 20, 8, 0))}
    )
    cache_before = dict(twin.get_interfloor_cache())
    ex_wk_closed, ex_kt = exogenous_projection.project_horizon_exogenous(
        hf_cool,
        twin,
        current_screen_small_pos=0.0,
        current_screen_large_pos=0.0,
        live_room_temps_c={"slaapkamer": 18.0, "badkamer": 22.0},
        q_int_kt_now_w=200.0,
        planned_q_fh_1e_w=(1200.0, 400.0, 0.0),
    )
    ex_wk_open, _ = exogenous_projection.project_horizon_exogenous(
        hf_cool,
        twin,
        current_screen_small_pos=100.0,
        current_screen_large_pos=100.0,
    )
    ex_wk_warm, _ = exogenous_projection.project_horizon_exogenous(
        hf_warm,
        twin,
        current_screen_small_pos=0.0,
        current_screen_large_pos=0.0,
    )

    # Read-only interfloor cache is NEVER mutated!
    assert twin.get_interfloor_cache() == cache_before
    # Hold k=0..8 (0..7200 s): attenuated; k>=12 (>=10800 s): matches open when cool.
    for k in range(9):
        assert ex_wk_closed[k].i_sol_wm2 < 0.30 * ex_wk_open[k].i_sol_wm2
    for k in (12, 13):
        assert ex_wk_closed[k].i_sol_wm2 == pytest.approx(
            ex_wk_open[k].i_sol_wm2, rel=1e-9
        )
        assert ex_wk_warm[k].i_sol_wm2 < 0.30 * ex_wk_open[k].i_sol_wm2

    # BETA_DOWN_1E_LEAK (25%) + BASELOAD_WK_W (50 W) and kt exponential decay.
    assert ex_wk_closed[0].q_int_known_w == pytest.approx(50.0 + 300.0)
    assert ex_wk_closed[1].q_int_known_w == pytest.approx(50.0 + 100.0)
    assert ex_wk_closed[2].q_int_known_w == pytest.approx(50.0)
    assert ex_kt[0].q_int_known_w == pytest.approx(200.0 * math.exp(-450.0 / 3600.0))
    assert ex_kt[4].q_int_known_w < ex_kt[0].q_int_known_w

    # Custom twin PV geometry halves kWp -> higher inferred irradiance.
    ex_wk_half, _ = exogenous_projection.project_horizon_exogenous(
        hf_cool,
        StubTwin(pv_peak_kwp=building.PV_PEAK_KWP * 0.5),
    )
    assert ex_wk_half[0].i_sol_wm2 > 1.5 * ex_wk_open[0].i_sol_wm2

    for raw_d, open_win, exp_d in (
        (-900.0, False, -250.0),
        (1000.0, False, 350.0),
        (120.0, False, 120.0),
        (200.0, True, 0.0),
        (float("nan"), False, 0.0),
    ):
        snap = contracts.ZoneSnapshot(
            zone="wk",
            ts_utc=t0,
            state=contracts.ThermalState(19.5, 22.0, raw_d),
            t_surface_est_c=21.2,
            t_air_meas_c=19.5,
            t_floor_std_c=0.3,
            q_fh_now_w=0.0,
            t_hindcast_6h_c=None,
            sensor_stale=False,
            open_window_active=open_win,
            stored_slab_energy_wh=15_000.0,
            params=priors.DAY1_PRIORS_WK,
            rmse_6h_c=None,
        )
        assert planner_objective.clip_planner_initial_state(
            snap
        ).d_est_w == pytest.approx(exp_d)


# ---------------------------------------------------------------------------
# 3. schedule_projection.py: ZoneDemand Sum-Types, Boost, Vacation & Leads
# ---------------------------------------------------------------------------


def test_schedule_projection_priority_zone_demand_and_manual_off() -> None:
    """Verifies `ScheduleContext` -> `ZoneDemand` sum-types & strict ManualOff."""
    opts = cc.UserPlannerOptions()
    day = datetime.date(2026, 2, 10)  # Workday Tuesday
    t_now = _local_utc(day, 14, 0)
    t_exp = time_utils.compute_next_2300_local_utc(t_now)
    assert t_exp == _local_utc(day, 23, 0)

    def _ctx(
        live: cc.ZoneLiveState,
        *,
        mode: cc.EffectiveModeSnapshot | None = None,
        overrides: Sequence[cc.ZoneOverride] = (),
        guests_active: bool = False,
        guests_until_utc: int | None = None,
    ) -> schedule_projection.ScheduleContext:
        return schedule_projection.ScheduleContext(
            now_utc=t_now,
            mode=mode or _make_mode(cc.SystemMode.SLIM),
            options=opts,
            live_states={live.zone_key: live},
            zone_overrides=overrides,
            schedules_by_entity=_standard_schedules(),
            guests_active=guests_active,
            guests_until_utc=guests_until_utc,
        )

    gk = zones.ZoneKey.LOGEERKAMER
    ovr = cc.ManualTempOverride(gk, 21.5, t_now, t_exp)

    # Priority 1: GlobalStop (Zomer / WP Cool) beats stale, off, override.
    live_bad = _make_live_state(
        gk, t_air_c=8.5, sensor_stale=True, manifold_offline=True, hvac_off=True
    )
    assert schedule_projection.resolve_zone_demand(
        _ctx(
            live_bad,
            mode=_make_mode(cc.SystemMode.ZOMER),
            overrides=(ovr,),
            guests_active=True,
        ),
        gk,
    ) == cc.GlobalStop(cc.ReasonCode.SUMMER)
    assert schedule_projection.resolve_zone_demand(
        _ctx(live_bad, mode=_make_mode(cc.SystemMode.ZOMER, cooling_active=True)),
        gk,
    ) == cc.GlobalStop(cc.ReasonCode.WP_COOLING)

    # Priority 2: SensorLockout beats ManualOff!
    assert schedule_projection.resolve_zone_demand(
        _ctx(live_bad), gk
    ) == cc.SensorLockout(cc.ReasonCode.MANIFOLD_OFFLINE)
    assert schedule_projection.resolve_zone_demand(
        _ctx(_make_live_state(gk, t_air_c=8.5, sensor_stale=True, hvac_off=True)), gk
    ) == cc.SensorLockout(cc.ReasonCode.SENSOR_STALE)

    # Priority 3: ManualOff ("Uit is uit") stays ManualOff() even at < 10 °C.
    assert (
        schedule_projection.resolve_zone_demand(
            _ctx(_make_live_state(gk, t_air_c=8.5, hvac_off=True)), gk
        )
        == cc.ManualOff()
    )
    assert (
        schedule_projection.resolve_zone_demand(
            _ctx(_make_live_state(gk, t_air_c=18.0, hvac_off=True)), gk
        )
        == cc.ManualOff()
    )

    # Priority 4 (AFWEZIG) beats override & Logees.
    live_ok = _make_live_state(gk, t_air_c=18.0)
    d_away = schedule_projection.resolve_zone_demand(
        _ctx(
            live_ok,
            mode=_make_mode(cc.SystemMode.AFWEZIG),
            overrides=(ovr,),
            guests_active=True,
        ),
        gk,
    )
    assert isinstance(d_away, cc.ActiveTarget)
    assert d_away.source is cc.SetpointSource.AWAY
    assert d_away.t_set_c == pytest.approx(15.5)

    # Override beats Logees; Logees beats fixed comfort (15.5 °C).
    d_ovr = schedule_projection.resolve_zone_demand(
        _ctx(live_ok, overrides=(ovr,), guests_active=True), gk
    )
    assert isinstance(d_ovr, cc.ActiveTarget)
    assert d_ovr.source is cc.SetpointSource.OVERRIDE
    assert d_ovr.t_set_c == pytest.approx(21.5)

    d_guests = schedule_projection.resolve_zone_demand(
        _ctx(live_ok, guests_active=True, guests_until_utc=t_now + 3600), gk
    )
    assert isinstance(d_guests, cc.ActiveTarget)
    assert d_guests.source is cc.SetpointSource.GUESTS
    assert d_guests.t_set_c == pytest.approx(19.5)

    d_fixed = schedule_projection.resolve_zone_demand(
        _ctx(live_ok, guests_active=True, guests_until_utc=t_now), gk
    )
    assert isinstance(d_fixed, cc.ActiveTarget)
    assert d_fixed.source is cc.SetpointSource.FIXED_COMFORT
    assert d_fixed.t_set_c == pytest.approx(15.5)

    # Per-zone Workday separation when HA reports a weekday as a non-workday
    # (e.g. Easter Monday 2026-04-06), vs plain Mon-Fri fallback when omitted.
    holiday_date = datetime.date(2026, 4, 6)
    t_holiday = _local_utc(holiday_date, 10, 0)
    all_live = {zk: _make_live_state(zk) for zk in opts.zone_profiles}
    ctx_holiday = schedule_projection.ScheduleContext(
        now_utc=t_holiday,
        mode=_make_mode(cc.SystemMode.SLIM),
        options=opts,
        live_states=all_live,
        schedules_by_entity=_standard_schedules(),
        workdays_by_date={holiday_date: False},
    )
    demands = schedule_projection.resolve_all_zone_demands(ctx_holiday)
    wk_d = demands[zones.ZoneKey.WK]
    kt_d = demands[zones.ZoneKey.KANTOOR]
    wk1_d = demands[zones.ZoneKey.WERKKAMER_1E]
    assert isinstance(wk_d, cc.ActiveTarget)
    assert wk_d.t_set_c == pytest.approx(19.5)
    assert isinstance(kt_d, cc.ActiveTarget)
    assert kt_d.t_set_c == pytest.approx(16.0)
    assert isinstance(wk1_d, cc.ActiveTarget)
    assert wk1_d.t_set_c == pytest.approx(16.5)

    # Without HA workday override, Monday falls back to a regular Mon-Fri workday.
    ctx_fallback = replace(ctx_holiday, workdays_by_date={})
    demands_fb = schedule_projection.resolve_all_zone_demands(ctx_fallback)
    kt_fb = demands_fb[zones.ZoneKey.KANTOOR]
    assert isinstance(kt_fb, cc.ActiveTarget)
    assert kt_fb.t_set_c == pytest.approx(20.0)


def test_schedule_projection_wk_boost_and_downward_override_isolation() -> None:
    """`wk` boost sets flag; downward override preserves `t_comfort_day_c`."""
    opts = cc.UserPlannerOptions()
    day = datetime.date(2026, 2, 10)
    t_2100 = _local_utc(day, 21, 0)
    t_2300 = _local_utc(day, 23, 0)
    grid = _quarter_grid_utc(t_2100, 16)  # 21:00..00:45
    horizon = cc.HorizonForecast(
        t0_utc=t_2100,
        slots=tuple(
            cc.ForecastSlot(
                ts, 0.10, 5.0, 3.0, 80.0, "forecast", 0.0, "forecast_solar", 0.5
            )
            for ts in grid
        ),
        quality=cc.ForecastQuality.SHORT_HORIZON,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=True,
    )
    live_wk = {zones.ZoneKey.WK: _make_live_state(zones.ZoneKey.WK)}

    # 1. BoostOverride on `wk` sets `wk_boost_active=True`; newest tiebreak wins.
    ov_old = cc.ManualTempOverride(zones.ZoneKey.WK, 22.0, t_2100 + 60, t_2300)
    ov_boost = cc.BoostOverride(zones.ZoneKey.WK, 20.5, t_2100 + 120, t_2300)
    ctx_boost = schedule_projection.ScheduleContext(
        now_utc=t_2100,
        mode=_make_mode(cc.SystemMode.SLIM),
        options=opts,
        live_states=live_wk,
        zone_overrides=(ov_old, ov_boost),
        schedules_by_entity=_standard_schedules(),
    )
    sched_boost = schedule_projection.build_wk_horizon_schedule(ctx_boost, horizon)
    assert sched_boost.wk_boost_active is True
    assert sched_boost.t_comfort_day_c == pytest.approx(19.5)
    assert all(sched_boost.t_set_c[k] == pytest.approx(20.5) for k in range(8))
    assert all(sched_boost.t_warm_anchor_c[k] == pytest.approx(20.5) for k in range(8))
    assert sched_boost.t_set_c[8] == pytest.approx(17.5)
    assert sched_boost.t_warm_anchor_c[8] == pytest.approx(19.5)

    # 2. Downward override (17.0 °C tot 23:00) does NOT corrupt 36h `t_comfort_day_c`!
    ov_down = cc.ManualTempOverride(zones.ZoneKey.WK, 17.0, t_2100, t_2300)
    ctx_down = replace(ctx_boost, zone_overrides=(ov_down,))
    sched_down = schedule_projection.build_wk_horizon_schedule(ctx_down, horizon)
    assert sched_down.wk_boost_active is False
    assert sched_down.t_comfort_day_c == pytest.approx(19.5)
    assert all(sched_down.t_set_c[k] == pytest.approx(17.0) for k in range(8))
    assert all(sched_down.t_warm_anchor_c[k] == pytest.approx(17.0) for k in range(8))
    assert sched_down.t_set_c[8] == pytest.approx(17.5)
    assert sched_down.t_warm_anchor_c[8] == pytest.approx(19.5)

    # 3. `wk_heating_blocked` is True on ManualOff (until 23:00), SensorLockout,
    #    and GlobalStop, and False on ActiveTarget slots (incl. at/after 23:00).
    assert all(not b for b in sched_boost.wk_heating_blocked)
    assert len(sched_boost.wk_heating_blocked) == 16

    ov_off = cc.ManualOffOverride(zones.ZoneKey.WK, t_2100, t_2300)
    ctx_off = replace(ctx_boost, zone_overrides=(ov_off,))
    sched_off = schedule_projection.build_wk_horizon_schedule(ctx_off, horizon)
    assert sched_off.wk_boost_active is False
    assert sched_off.wk_heating_blocked == (True,) * 8 + (False,) * 8

    ctx_stale = replace(
        ctx_boost,
        live_states={
            zones.ZoneKey.WK: _make_live_state(zones.ZoneKey.WK, sensor_stale=True)
        },
        zone_overrides=(),
    )
    sched_stale = schedule_projection.build_wk_horizon_schedule(ctx_stale, horizon)
    assert sched_stale.wk_heating_blocked == (True,) * 16

    ctx_zomer = replace(
        ctx_boost,
        mode=_make_mode(cc.SystemMode.ZOMER),
        zone_overrides=(),
    )
    sched_zomer = schedule_projection.build_wk_horizon_schedule(ctx_zomer, horizon)
    assert sched_zomer.wk_heating_blocked == (True,) * 16

    # 4. SLIM keeps night `t_warm_anchor_c == t_comfort_day_c` (19.5 °C,
    #    NOT 17.5 °C) even on flat-price/fallback horizons so morning preheat is
    #    never clipped by air_ceiling_c!
    t_0100 = _local_utc(day, 1, 0)
    night_grid = _quarter_grid_utc(t_0100, 32)  # 01:00..08:45
    night_horizon = cc.HorizonForecast(
        t0_utc=t_0100,
        slots=tuple(
            cc.ForecastSlot(
                ts, 0.10, 3.0, 3.0, 80.0, "forecast", 0.0, "forecast_solar", 0.5
            )
            for ts in night_grid
        ),
        quality=cc.ForecastQuality.FALLBACK,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=False,
    )
    ctx_night = schedule_projection.ScheduleContext(
        now_utc=t_0100,
        mode=_make_mode(cc.SystemMode.SLIM),
        options=opts,
        live_states=live_wk,
        schedules_by_entity=_standard_schedules(),
    )
    sched_night = schedule_projection.build_wk_horizon_schedule(
        ctx_night, night_horizon
    )
    assert sched_night.t_comfort_day_c == pytest.approx(19.5)
    # 01:00..06:45 (slots 0..23): inactive -> t_set=17.5, anchor stays 19.5!
    assert all(sched_night.t_set_c[k] == pytest.approx(17.5) for k in range(24))
    assert all(sched_night.t_warm_anchor_c[k] == pytest.approx(19.5) for k in range(24))
    # 07:00..08:45 (slots 24..31): schedule active -> t_set=19.5, anchor=19.5.
    assert all(sched_night.t_set_c[k] == pytest.approx(19.5) for k in range(24, 32))
    assert all(
        sched_night.t_warm_anchor_c[k] == pytest.approx(19.5) for k in range(24, 32)
    )


def test_schedule_projection_vacation_preheat_and_werkkamer_1e_leads() -> None:
    """Verifies unified `AFWEZIG` vacation return, terminal value, and preheat leads."""
    opts = cc.UserPlannerOptions()
    day = datetime.date(2026, 2, 10)  # Workday Tuesday
    t_now = _local_utc(day, 6, 0)
    t_return = t_now + 10 * 3600  # 16:00 local
    grid = _quarter_grid_utc(t_now, 48)
    horizon = cc.HorizonForecast(
        t0_utc=t_now,
        slots=tuple(
            cc.ForecastSlot(
                ts, 0.10, 2.0, 3.0, 80.0, "forecast", 0.0, "forecast_solar", 0.5
            )
            for ts in grid
        ),
        quality=cc.ForecastQuality.FULL,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=True,
    )
    ctx_vac = schedule_projection.ScheduleContext(
        now_utc=t_now,
        mode=_make_mode(cc.SystemMode.AFWEZIG),
        options=opts,
        live_states={z: _make_live_state(z, t_air_c=15.5) for z in opts.zone_profiles},
        schedules_by_entity=_standard_schedules(),
        vacation_return_utc=t_return,
    )
    ctx_guests = replace(ctx_vac, guests_active=True)
    t_late = _local_utc(day, 23, 30)  # Outside wk (07-23) & office (09-17)
    ctx_late = replace(ctx_vac, vacation_return_utc=t_late)
    ctx_indef = replace(ctx_vac, vacation_return_utc=None)

    def _assert_away(
        ctx: schedule_projection.ScheduleContext,
        zone: cc.ZoneKey,
        comfort_c: float,
        *,
        ts_utc: int | None = None,
        bundled: bool = False,
        urgent: bool = False,
    ) -> None:
        demand = schedule_projection.resolve_zone_demand(ctx, zone, ts_utc=ts_utc)
        assert isinstance(demand, cc.ActiveTarget)
        assert demand.source is cc.SetpointSource.AWAY
        assert demand.t_set_c == pytest.approx(15.5)
        assert demand.t_comfort_day_c == pytest.approx(comfort_c)
        assert demand.preheat_bundled_window is bundled
        assert demand.preheat_urgent is urgent

    # Pre-return AWAY: 15.5 °C, return comfort (or guests_temp_c), & preheat windows.
    _assert_away(ctx_vac, cc.ZoneKey.WK, 19.5, ts_utc=grid[8])
    _assert_away(ctx_guests, cc.ZoneKey.LOGEERKAMER, 19.5)
    _assert_away(ctx_vac, cc.ZoneKey.KANTOOR, 20.0, bundled=True)
    _assert_away(ctx_late, cc.ZoneKey.KANTOOR, 20.0)
    _assert_away(ctx_vac, cc.ZoneKey.WERKKAMER_1E, 20.0, ts_utc=grid[0])
    _assert_away(ctx_vac, cc.ZoneKey.WERKKAMER_1E, 20.0, ts_utc=grid[8], bundled=True)
    _assert_away(
        ctx_vac,
        cc.ZoneKey.WERKKAMER_1E,
        20.0,
        ts_utc=grid[16],
        bundled=True,
        urgent=True,
    )

    # At/after return: falls through to Priorities 5-7 (incl. night setback 17.5 °C).
    for ctx_ret, ts_ret, want_source, want_set_c in (
        (ctx_vac, t_return, cc.SetpointSource.SCHEDULE_ACTIVE, 19.5),
        (ctx_late, t_late, cc.SetpointSource.SCHEDULE_INACTIVE, 17.5),
    ):
        wk_at = schedule_projection.resolve_zone_demand(
            ctx_ret, cc.ZoneKey.WK, ts_utc=ts_ret
        )
        assert isinstance(wk_at, cc.ActiveTarget)
        assert wk_at.source is want_source
        assert wk_at.t_set_c == pytest.approx(want_set_c)

    # find_next_zone_active_start_utc: in-schedule, skip-to-next-block, guests,
    # indefinite away, >36 h lookahead cutoffs, and post-return fallthrough.
    find_next_active = schedule_projection.find_next_zone_active_start_utc
    next_kt = _local_utc(datetime.date(2026, 2, 11), 9, 0)
    assert find_next_active(ctx_vac, cc.ZoneKey.KANTOOR) == t_return
    assert find_next_active(ctx_late, cc.ZoneKey.KANTOOR) == next_kt
    assert find_next_active(ctx_guests, cc.ZoneKey.LOGEERKAMER) == t_return
    assert find_next_active(ctx_vac, cc.ZoneKey.LOGEERKAMER) is None
    assert find_next_active(ctx_indef, cc.ZoneKey.KANTOOR) is None
    ctx_over_36h = replace(ctx_vac, vacation_return_utc=t_now + 37 * 3600)
    assert find_next_active(ctx_over_36h, cc.ZoneKey.WK) is None
    t_after_36h = _local_utc(datetime.date(2026, 2, 12), 8, 45)
    ctx_after = replace(ctx_vac, vacation_return_utc=t_after_36h)
    t_eval_after = _local_utc(day, 20, 45)
    assert find_next_active(ctx_after, cc.ZoneKey.KANTOOR, ts_utc=t_eval_after) is None
    assert find_next_active(ctx_late, cc.ZoneKey.KANTOOR, ts_utc=t_late) == next_kt
    assert (
        find_next_active(ctx_vac, cc.ZoneKey.KANTOOR, ts_utc=t_return + 3600) == next_kt
    )

    # build_wk_horizon_schedule: step-up at return, uniform 19.5 anchor, terminal flag.
    for ctx_wk, want_t_set, want_terminal in (
        (ctx_vac, (15.5,) * 40 + (19.5,) * 8, True),
        (ctx_late, (15.5,) * 48, False),
        (ctx_indef, (15.5,) * 48, False),
    ):
        sched = schedule_projection.build_wk_horizon_schedule(ctx_wk, horizon)
        assert sched.t_set_c == want_t_set
        assert sched.t_warm_anchor_c == (19.5,) * 48
        assert sched.enable_terminal_value is want_terminal

    # `werkkamer_1e` unmodeled preheat lead slots [2..24] & bundled/urgent windows.
    for t_air_c, want_slots in ((17.5, 16), (16.5, 24), (18.9, 3), (19.5, 2)):
        lead = schedule_projection.compute_unmodeled_preheat_lead_slots(
            t_air_c, 19.0, 0.45, 30
        )
        assert lead == want_slots

    prof_wk1 = replace(
        opts.zone_profiles[zones.ZoneKey.WERKKAMER_1E], comfort_temp_c=19.0
    )
    opts_wk1 = replace(
        opts, zone_profiles={**opts.zone_profiles, zones.ZoneKey.WERKKAMER_1E: prof_wk1}
    )

    def _demand_wk1(h: int, m: int, t_air: float) -> cc.ActiveTarget:
        ts = _local_utc(day, h, m)
        ctx = schedule_projection.ScheduleContext(
            now_utc=ts,
            mode=_make_mode(cc.SystemMode.SLIM),
            options=opts_wk1,
            live_states={
                zones.ZoneKey.WERKKAMER_1E: _make_live_state(
                    zones.ZoneKey.WERKKAMER_1E, t_air_c=t_air
                )
            },
            schedules_by_entity=_standard_schedules(),
        )
        dem = schedule_projection.resolve_zone_demand(ctx, zones.ZoneKey.WERKKAMER_1E)
        assert isinstance(dem, cc.ActiveTarget)
        return dem

    # Lead = 240 min, BUNDLE_FLEX_WINDOW_MIN = 120 min -> flex at 03:00 (360 min).
    assert schedule_projection.BUNDLE_FLEX_WINDOW_MIN == 120
    d_0245 = _demand_wk1(2, 45, 17.5)
    assert d_0245.preheat_bundled_window is False
    assert d_0245.preheat_urgent is False
    d_0330 = _demand_wk1(3, 30, 17.5)
    assert d_0330.preheat_bundled_window is True
    assert d_0330.preheat_urgent is False
    d_0500 = _demand_wk1(5, 0, 17.5)
    assert d_0500.preheat_bundled_window is True
    assert d_0500.preheat_urgent is True
    assert d_0500.reason is cc.ReasonCode.SCHEDULE_PREHEAT
    # Within Schmitt hold band [18.85, 19.15) stays urgent for zone_arbiter hold;
    # at/above upper hysteresis bound (19.15 °C) -> NOT urgent.
    assert _demand_wk1(8, 30, 18.9).preheat_urgent is True
    assert _demand_wk1(8, 30, 19.2).preheat_urgent is False


def test_kantoor_floor_piggyback_uses_24h_window_never_urgent() -> None:
    """`HYBRIDE_KANTOOR` opens floor piggyback within 24 h of workday, never urgent."""
    zone = zones.ZoneKey.KANTOOR
    base = cc.UserPlannerOptions()
    office_profile = replace(
        base.zone_profiles[zone], comfort_temp_c=19.0, inactive_temp_c=16.5
    )
    options = replace(base, zone_profiles={**base.zone_profiles, zone: office_profile})

    def _resolve(
        day: datetime.date, hour: int, *, air_temp_c: float = 16.8
    ) -> cc.ActiveTarget:
        ctx = schedule_projection.ScheduleContext(
            now_utc=_local_utc(day, hour, 0),
            mode=_make_mode(cc.SystemMode.SLIM),
            options=options,
            live_states={zone: _make_live_state(zone, t_air_c=air_temp_c)},
            schedules_by_entity=_standard_schedules(),
        )
        demand = schedule_projection.resolve_zone_demand(ctx, zone)
        assert isinstance(demand, cc.ActiveTarget)
        return demand

    sunday = datetime.date(2026, 2, 15)
    tuesday = datetime.date(2026, 2, 10)
    saturday = datetime.date(2026, 2, 14)

    assert _resolve(sunday, 8).preheat_bundled_window is False  # 25 h before Mon 09:00
    assert _resolve(saturday, 8).preheat_bundled_window is False

    sunday_in_window = _resolve(sunday, 9)  # 24 h before Mon 09:00
    assert sunday_in_window.preheat_bundled_window is True
    assert sunday_in_window.preheat_urgent is False
    assert sunday_in_window.t_set_c == 16.5
    assert sunday_in_window.t_comfort_day_c == 19.0

    tuesday_night = _resolve(tuesday, 2)
    assert tuesday_night.preheat_bundled_window is True
    assert tuesday_night.preheat_urgent is False
    assert tuesday_night.reason is cc.ReasonCode.SCHEDULE_PREHEAT

    warm_office = _resolve(tuesday, 2, air_temp_c=19.2)
    assert warm_office.preheat_bundled_window is False
    assert warm_office.preheat_urgent is False


def test_unmodeled_slow_room_bundles_9h_while_urgent_caps_at_6h() -> None:
    """Slow upper room opens bundle window at 9 h while urgent stays capped at 6 h."""
    zone = zones.ZoneKey.WERKKAMER_1E
    base = cc.UserPlannerOptions()
    slow_profile = replace(
        base.zone_profiles[zone],
        comfort_temp_c=19.0,
        inactive_temp_c=16.5,
        preheat_rate_c_per_h=0.20,
        preheat_dead_time_min=30,
    )
    options = replace(base, zone_profiles={**base.zone_profiles, zone: slow_profile})
    monday = datetime.date(2026, 2, 9)
    tuesday = datetime.date(2026, 2, 10)

    for day, hour, minute, want_bundled, want_urgent in (
        (monday, 23, 45, False, False),  # 555 min before 09:00
        (tuesday, 0, 0, True, False),  # 540 min (9 h) before 09:00
        (tuesday, 2, 45, True, False),  # 375 min before 09:00
        (tuesday, 3, 0, True, True),  # 360 min (6 h) before 09:00
    ):
        ctx = schedule_projection.ScheduleContext(
            now_utc=_local_utc(day, hour, minute),
            mode=_make_mode(cc.SystemMode.SLIM),
            options=options,
            live_states={zone: _make_live_state(zone, t_air_c=17.0)},
            schedules_by_entity=_standard_schedules(),
        )
        demand = schedule_projection.resolve_zone_demand(ctx, zone)
        assert isinstance(demand, cc.ActiveTarget)
        assert demand.preheat_bundled_window is want_bundled
        assert demand.preheat_urgent is want_urgent


# ---------------------------------------------------------------------------
# 4. time_utils & Jeroen.nl Price Forecast Overlay + Pre-14:00 Planner Loop
# ---------------------------------------------------------------------------


def test_time_utils_parse_ts_utc_and_quarter_alignment() -> None:
    """`time_utils` parses Jeroen.nl space-separated UTC, ISO & aligns quarters."""
    assert time_utils.QUARTER_S == 900
    assert time_utils.HALF_QUARTER_S == 450

    expected_utc = _utc_epoch(2026, 12, 28, 23, 0)
    # Jeroen.nl `datum_utc` space-separated UTC string format.
    assert time_utils.parse_ts_utc("2026-12-28 23:00:00") == expected_utc
    assert time_utils.parse_ts_utc("  2026-12-28 23:00:00  ") == expected_utc
    assert time_utils.parse_ts_utc("2026-12-28T23:00:00Z") == expected_utc
    assert time_utils.parse_ts_utc("2026-12-29T00:00:00+01:00") == expected_utc
    assert time_utils.parse_ts_utc(str(expected_utc)) == expected_utc
    assert time_utils.parse_ts_utc(expected_utc) == expected_utc
    assert time_utils.parse_ts_utc(expected_utc + 0.9) == expected_utc
    naive_utc_dt = datetime.datetime(2026, 12, 28, 23, 0, tzinfo=datetime.UTC).replace(
        tzinfo=None
    )
    assert time_utils.parse_ts_utc(naive_utc_dt) == expected_utc
    assert (
        time_utils.parse_ts_utc(
            datetime.datetime(2026, 12, 28, 23, 0, tzinfo=datetime.UTC)
        )
        == expected_utc
    )

    for bad_ts in (None, "", "   ", "not-a-timestamp", True, False, math.nan, math.inf):
        assert time_utils.parse_ts_utc(bad_ts) is None

    # Quarter floor alignment and slot midpoint.
    assert time_utils.align_to_quarter_utc(expected_utc) == expected_utc
    assert time_utils.align_to_quarter_utc(expected_utc + 1) == expected_utc
    assert time_utils.align_to_quarter_utc(expected_utc + 899.9) == expected_utc
    assert time_utils.align_to_quarter_utc(expected_utc + 900) == expected_utc + 900
    assert time_utils.quarter_midpoint_utc(expected_utc) == expected_utc + 450


def test_parse_jeroen_price_forecast_decimals_dst_and_validation() -> None:
    """`parse_jeroen_price_forecast` handles Dutch decimals, DST fall-back & errors."""
    t_f0 = _utc_epoch(2026, 10, 25, 0, 15)  # 02:15 CEST (fold=0)
    t_f1 = _utc_epoch(2026, 10, 25, 1, 15)  # 02:15 CET  (fold=1)
    t_neg = _utc_epoch(2026, 10, 25, 12, 0)
    t_num = _utc_epoch(2026, 10, 25, 12, 15)
    t_zero = _utc_epoch(2026, 10, 25, 12, 30)

    raw_rows = [
        # Out-of-order valid rows with Dutch comma decimals, negatives & numerics.
        {"datum_utc": "2026-10-25 12:30:00", "prijs_excl_belastingen": 0},
        {"datum_utc": "2026-10-25 01:15:00", "prijs_excl_belastingen": "0,094500"},
        {"datum_utc": "2026-10-25 12:00:00", "prijs_excl_belastingen": "-0,042100"},
        {"datum_utc": "2026-10-25 00:15:00", "prijs_excl_belastingen": "0,073320"},
        {"datum_utc": "2026-10-25 12:15:00", "prijs_excl_belastingen": 0.125},
        # Invalid rows that must be rejected cleanly.
        {"datum_utc": "2026-10-25 13:00:00", "prijs_excl_belastingen": True},
        {"datum_utc": "2026-10-25 13:15:00", "prijs_excl_belastingen": False},
        {"datum_utc": "2026-10-25 13:30:00", "prijs_excl_belastingen": float("nan")},
        {"datum_utc": "2026-10-25 13:45:00", "prijs_excl_belastingen": float("inf")},
        {"datum_utc": "2026-10-25 14:00:00", "prijs_excl_belastingen": float("-inf")},
        {"datum_utc": "2026-10-25 14:15:00", "prijs_excl_belastingen": "nan"},
        {"datum_utc": "2026-10-25 14:30:00", "prijs_excl_belastingen": "not-a-number"},
        {"datum_utc": "bad-date", "prijs_excl_belastingen": "0,100000"},
        {"datum_utc": None, "prijs_excl_belastingen": "0,100000"},
        {"datum_utc": "2026-10-25 14:45:00"},
        "not-a-row-mapping",
        123,
        None,
    ]

    parsed = forecast_prices.parse_jeroen_price_forecast(raw_rows)
    assert list(parsed.keys()) == [t_f0, t_f1, t_neg, t_num, t_zero]
    assert t_f1 - t_f0 == 3600
    assert parsed[t_f0] == pytest.approx(0.07332)
    assert parsed[t_f1] == pytest.approx(0.0945)
    assert parsed[t_neg] == pytest.approx(-0.0421)
    assert parsed[t_num] == pytest.approx(0.125)
    assert parsed[t_zero] == pytest.approx(0.0)

    # Non-list / scalar / string payloads return empty dict.
    bad_payloads: tuple[object, ...] = (None, {}, "[]", b"[]", 42, True)
    for bad_payload in bad_payloads:
        assert forecast_prices.parse_jeroen_price_forecast(bad_payload) == {}


def test_should_poll_price_forecast_cadence_cooldown_and_rate_limit() -> None:
    """`should_poll_price_forecast` enforces 2x/day anchors, 4h/18h bounds & 429."""
    assert forecast_prices.PRICE_FORECAST_POLL_LOCAL_TIMES == ((5, 15), (13, 30))
    assert forecast_prices.PRICE_FORECAST_MIN_POLL_S == 14_400
    assert forecast_prices.PRICE_FORECAST_NORMAL_REFRESH_S == 64_800

    day1 = datetime.date(2026, 2, 10)
    day2 = datetime.date(2026, 2, 11)

    # 1. Cold start (`fetched_utc=None`) polls immediately; once fetched, even
    #    `has_future_slots=False` is blocked by the 4 h hard minimum cooldown.
    t_0900 = _local_utc(day1, 9, 0)
    assert (
        forecast_prices.should_poll_price_forecast(t_0900, None, has_future_slots=True)
        is True
    )
    assert (
        forecast_prices.should_poll_price_forecast(t_0900, None, has_future_slots=False)
        is True
    )
    for short_age_s in (
        15 * 60,
        3 * 3600,
        forecast_prices.PRICE_FORECAST_MIN_POLL_S - 1,
    ):
        assert (
            forecast_prices.should_poll_price_forecast(
                t_0900,
                t_0900 - short_age_s,
                has_future_slots=False,
            )
            is False
        )
    assert (
        forecast_prices.should_poll_price_forecast(
            t_0900,
            t_0900 - forecast_prices.PRICE_FORECAST_MIN_POLL_S,
            has_future_slots=False,
        )
        is True
    )

    # 2. Exact 2x/day steady-state cadence (05:15 and 13:30 local).
    fetched_0515 = _local_utc(day1, 5, 15)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day1, 9, 0), fetched_0515, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day1, 13, 29), fetched_0515, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day1, 13, 30), fetched_0515, has_future_slots=True
        )
        is True
    )

    fetched_1330 = _local_utc(day1, 13, 30)
    for check_dt in (
        _local_utc(day1, 17, 30),
        _local_utc(day1, 23, 45),
        _local_utc(day2, 1, 30),  # 12h after 13:30 — MUST NOT trigger!
        _local_utc(day2, 5, 14),
    ):
        assert (
            forecast_prices.should_poll_price_forecast(
                check_dt, fetched_1330, has_future_slots=True
            )
            is False
        )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day2, 5, 15), fetched_1330, has_future_slots=True
        )
        is True
    )

    # 3. 4 h hard minimum cooldown blocks crossing 13:30 too soon after 10:00 fetch.
    fetched_1000 = _local_utc(day1, 10, 0)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day1, 13, 30), fetched_1000, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day1, 13, 59), fetched_1000, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day1, 14, 0), fetched_1000, has_future_slots=True
        )
        is True
    )

    # 4. 18 h fallback ceiling triggers before today's 05:15 anchor.
    fetched_1030 = _local_utc(day1, 10, 30)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day2, 4, 29), fetched_1030, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day2, 4, 30), fetched_1030, has_future_slots=True
        )
        is True
    )

    # 5. Small backward NTP clock jitter (-300 s .. -1 s) respects the 4 h cooldown,
    #    while large future-timestamp corruption (< -300 s) triggers an immediate poll.
    assert (
        forecast_prices.should_poll_price_forecast(
            fetched_1000 - 1, fetched_1000, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            fetched_1000 - 300, fetched_1000, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            fetched_1000 - 301, fetched_1000, has_future_slots=True
        )
        is True
    )

    # 6. Persisted 429 rate_limit_reset_utc blocks until reset passes.
    reset_utc = _local_utc(day2, 0, 0)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(day1, 13, 30),
            None,
            rate_limit_reset_utc=reset_utc,
            has_future_slots=False,
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            reset_utc - 1,
            fetched_0515,
            rate_limit_reset_utc=reset_utc,
            has_future_slots=True,
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            reset_utc,
            None,
            rate_limit_reset_utc=reset_utc,
            has_future_slots=False,
        )
        is True
    )


def test_should_poll_price_forecast_eu_dst_spring_and_fall_anchors() -> None:
    """`should_poll_price_forecast` triggers 05:15 & 13:30 across 23h/25h EU-DST."""
    # Spring-forward: Sunday 2026-03-29 (23h day, 02:00 CET -> 03:00 CEST).
    spr_prev = datetime.date(2026, 3, 28)
    spr_day = datetime.date(2026, 3, 29)
    spr_fetched_prev = _local_utc(spr_prev, 13, 30)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(spr_day, 5, 14), spr_fetched_prev, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(spr_day, 5, 15), spr_fetched_prev, has_future_slots=True
        )
        is True
    )

    spr_fetched_0515 = _local_utc(spr_day, 5, 15)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(spr_day, 13, 29), spr_fetched_0515, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(spr_day, 13, 30), spr_fetched_0515, has_future_slots=True
        )
        is True
    )

    # 4 h cooldown measures elapsed UTC seconds across the skipped 02:00 hour:
    # 01:00 CET -> 05:15 CEST is only 3h15m UTC (< 4 h), unlocked at 06:00 CEST.
    spr_fetched_0100 = _local_utc(spr_day, 1, 0)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(spr_day, 5, 15), spr_fetched_0100, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(spr_day, 6, 0), spr_fetched_0100, has_future_slots=True
        )
        is True
    )

    # Fall-back: Sunday 2026-10-25 (25h day, 03:00 CEST -> 02:00 CET).
    aut_prev = datetime.date(2026, 10, 24)
    aut_day = datetime.date(2026, 10, 25)
    aut_fetched_prev = _local_utc(aut_prev, 13, 30)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(aut_day, 5, 14), aut_fetched_prev, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(aut_day, 5, 15), aut_fetched_prev, has_future_slots=True
        )
        is True
    )

    aut_fetched_0515 = _local_utc(aut_day, 5, 15)
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(aut_day, 13, 29), aut_fetched_0515, has_future_slots=True
        )
        is False
    )
    assert (
        forecast_prices.should_poll_price_forecast(
            _local_utc(aut_day, 13, 30), aut_fetched_0515, has_future_slots=True
        )
        is True
    )


def test_merge_price_forecast_cache_replacement_and_pruning() -> None:
    """Fresh forecast replaces prior forecast slots and prunes `< start_utc - 3600`."""
    start_utc = _utc_epoch(2026, 2, 10, 12, 0)
    prune_boundary = start_utc - forecast_prices.CACHE_PRUNE_GRACE_S

    old_only_ts = start_utc + 1800
    shared_ts = start_utc + 3600
    old_far_ts = start_utc + 7200
    existing = cc.ForecastCacheSnapshot(
        price_forecast_eur_kwh={
            prune_boundary - 900: 0.99,
            old_only_ts: 0.25,
            shared_ts: 0.20,
            old_far_ts: 0.18,
        },
        price_forecast_fetched_utc=start_utc - 8 * 3600,
    )

    # Fresh fetch replaces old forecast completely (does not merge/retain old slots)
    # while pruning incoming slots strictly older than `start_utc - 3600`.
    new_only_ts = start_utc + 5400
    replaced_prices, fetched_utc, reset_utc = (
        forecast_prices.merge_price_forecast_cache(
            existing,
            start_utc=start_utc,
            now_utc=start_utc,
            new_price_forecast={
                prune_boundary - 900: 0.50,
                prune_boundary: 0.11,
                shared_ts: 0.08,
                new_only_ts: 0.06,
            },
            price_forecast_fetched_utc=start_utc,
        )
    )
    assert replaced_prices == {
        prune_boundary: pytest.approx(0.11),
        shared_ts: pytest.approx(0.08),
        new_only_ts: pytest.approx(0.06),
    }
    assert old_only_ts not in replaced_prices
    assert old_far_ts not in replaced_prices
    assert prune_boundary - 900 not in replaced_prices
    assert fetched_utc == start_utc
    assert reset_utc is None

    # Unaligned start_utc aligns down to its 15-min boundary before pruning.
    unaligned_prices, _, _ = forecast_prices.merge_price_forecast_cache(
        existing,
        start_utc=start_utc + 450,
        now_utc=start_utc + 450,
        new_price_forecast={prune_boundary: 0.11, shared_ts: 0.08},
        price_forecast_fetched_utc=start_utc + 450,
    )
    assert prune_boundary in unaligned_prices

    # No new fetch: existing slots >= start_utc - 3600 survive while older ones prune.
    kept_prices, kept_fetched, kept_reset = forecast_prices.merge_price_forecast_cache(
        existing,
        start_utc=start_utc,
        now_utc=start_utc,
        new_price_forecast=None,
    )
    assert kept_prices == {
        old_only_ts: pytest.approx(0.25),
        shared_ts: pytest.approx(0.20),
        old_far_ts: pytest.approx(0.18),
    }
    assert kept_fetched == existing.price_forecast_fetched_utc
    assert kept_reset is None

    # Explicit clear wipes cache and timestamps.
    assert forecast_prices.merge_price_forecast_cache(
        existing,
        start_utc=start_utc,
        now_utc=start_utc,
        clear_price_forecast=True,
    ) == ({}, None, None)


def test_horizon_price_overlay_pre14_post14_expiry_kwh_and_truncation() -> None:
    """Settled-first Jeroen.nl overlay: pre-14:00, post-14:00, expiry, KWH & weather."""
    day = datetime.date(2026, 2, 10)
    t0 = _local_utc(day, 10, 0)  # Pre-14:00: 56 quarters remain in today (10:00..23:45)
    grid_160 = _quarter_grid_utc(t0, 160)

    epex_today_56 = {ts: 0.25 for ts in grid_160[:56]}
    jeroen_160 = {ts: (0.09 if idx < 56 else 0.05) for idx, ts in enumerate(grid_160)}
    weather_40h = _make_weather_anchors(t0, 40, t_out_c=5.0)

    # 1. Pre-14:00: EnergyZero today (56) + Jeroen.nl tomorrow (88) -> 144 FULL.
    cache_pre14 = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh=epex_today_56,
        epex_resolution="quarter",
        epex_fetched_utc=t0 - 3600,
        price_forecast_eur_kwh=jeroen_160,
        price_forecast_fetched_utc=t0 - 1800,
        weather_anchors=weather_40h,
        weather_fetched_utc=t0,
    )
    resolved_pre14 = forecast_prices.resolve_horizon_prices(cache_pre14, t0, now_utc=t0)
    assert resolved_pre14.contiguous_slots == 144
    assert resolved_pre14.covers_tomorrow is False
    assert resolved_pre14.use_flat_epex is False
    assert resolved_pre14.epex_is_fallback is False

    hf_pre14 = forecast_horizon.build_horizon_forecast(cache_pre14, now_utc=t0)
    assert len(hf_pre14.slots) == 144
    assert hf_pre14.quality is cc.ForecastQuality.FULL
    assert hf_pre14.covers_tomorrow is False
    assert hf_pre14.has_live_epex_prices is True
    assert hf_pre14.epex_settled_slots == 56
    assert hf_pre14.price_forecast_slots == 88
    for idx, slot in enumerate(hf_pre14.slots):
        if idx < 56:
            assert slot.price_source == "epex_settled"
            assert slot.p_kaal_eur_kwh == pytest.approx(0.25)
        else:
            assert slot.price_source == "jeroen_forecast"
            assert slot.p_kaal_eur_kwh == pytest.approx(0.05)

    # 2. Post-14:00 settlement: EnergyZero publishes tomorrow and immediately overrides.
    epex_settled_all = {
        ts: (0.25 if idx < 56 else 0.19) for idx, ts in enumerate(grid_160)
    }
    cache_post14 = replace(
        cache_pre14,
        epex_prices_eur_kwh=epex_settled_all,
        epex_fetched_utc=t0,
    )
    hf_post14 = forecast_horizon.build_horizon_forecast(cache_post14, now_utc=t0)
    assert len(hf_post14.slots) == 144
    assert hf_post14.covers_tomorrow is True
    assert hf_post14.epex_settled_slots == 144
    assert hf_post14.price_forecast_slots == 0
    assert all(s.price_source == "epex_settled" for s in hf_post14.slots)
    assert all(s.p_kaal_eur_kwh == pytest.approx(0.19) for s in hf_post14.slots[56:])

    # 3. Expired Jeroen.nl cache (> 36 h): ignored, falls back to EnergyZero-only.
    cache_expired = replace(
        cache_pre14,
        price_forecast_fetched_utc=t0
        - forecast_prices.PRICE_FORECAST_MAX_CACHE_AGE_S
        - 1,
    )
    hf_expired = forecast_horizon.build_horizon_forecast(cache_expired, now_utc=t0)
    assert len(hf_expired.slots) == 56
    assert hf_expired.covers_tomorrow is False
    assert hf_expired.has_live_epex_prices is True
    assert hf_expired.epex_settled_slots == 56
    assert hf_expired.price_forecast_slots == 0
    assert all(s.price_source == "epex_settled" for s in hf_expired.slots)

    # 4. OptimizationGoal.KWH: ignores Jeroen.nl and EPEX -> flat 0.10 €/kWh.
    hf_kwh = forecast_horizon.build_horizon_forecast(
        cache_pre14,
        now_utc=t0,
        optimization_goal=cc.OptimizationGoal.KWH,
    )
    assert len(hf_kwh.slots) == 144
    assert hf_kwh.quality is cc.ForecastQuality.FULL
    assert hf_kwh.has_live_epex_prices is False
    assert hf_kwh.epex_settled_slots == 0
    assert hf_kwh.price_forecast_slots == 0
    assert all(s.price_source == "flat_fallback" for s in hf_kwh.slots)
    assert all(
        s.p_kaal_eur_kwh == pytest.approx(forecast_prices.FLAT_REF_PRICE_EUR_KWH)
        for s in hf_kwh.slots
    )

    # 5. Weather shorter than 144 slots (80 slots: 20 hourly anchors + 3 tail ZOH).
    cache_short_weather = replace(
        cache_pre14,
        weather_anchors=_make_weather_anchors(t0, 20, t_out_c=5.0),
    )
    hf_short = forecast_horizon.build_horizon_forecast(cache_short_weather, now_utc=t0)
    assert len(hf_short.slots) == 80
    assert hf_short.epex_settled_slots == 56
    assert hf_short.price_forecast_slots == 24
    assert hf_short.epex_settled_slots + hf_short.price_forecast_slots == 80


def test_horizon_energyzero_outage_with_fresh_jeroen_forecast_only() -> None:
    """EnergyZero outage (0 settled slots) uses fresh Jeroen.nl forecast cleanly."""
    day = datetime.date(2026, 2, 10)
    t0 = _local_utc(day, 10, 0)
    grid_144 = _quarter_grid_utc(t0, 144)
    jeroen_144 = {
        ts: round(0.06 + 0.001 * (idx % 12), 5) for idx, ts in enumerate(grid_144)
    }

    cache_outage = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={},
        epex_fetched_utc=None,
        price_forecast_eur_kwh=jeroen_144,
        price_forecast_fetched_utc=t0 - 1800,
        weather_anchors=_make_weather_anchors(t0, 40, t_out_c=5.0),
        weather_fetched_utc=t0,
    )
    hf = forecast_horizon.build_horizon_forecast(cache_outage, now_utc=t0)
    assert len(hf.slots) == 144
    assert hf.quality is cc.ForecastQuality.FULL
    assert hf.has_live_epex_prices is True
    assert hf.epex_settled_slots == 0
    assert hf.price_forecast_slots == len(hf.slots)
    assert hf.covers_tomorrow is False
    assert all(slot.price_source == "jeroen_forecast" for slot in hf.slots)
    assert hf.slots[0].p_kaal_eur_kwh == pytest.approx(jeroen_144[t0])


def test_closed_loop_pre14_jeroen_overlay_shifts_cv_and_dhw_to_tomorrow_valley() -> (
    None
):
    """Zero-monkeypatch pre-14:00 loop: Jeroen.nl shifts CV & DHW to tomorrow valley."""
    day = datetime.date(2026, 2, 10)  # Workday Tuesday CET
    t0 = _local_utc(day, 10, 0)  # Pre-14:00: 56 quarters left today (10:00..23:45)
    grid_144 = _quarter_grid_utc(t0, 144)

    # Expensive EnergyZero prices today (slight dip 13:00..15:00 so EPEX-only picks it).
    epex_today = {
        ts: (0.27 if 12 <= idx < 20 else 0.34) for idx, ts in enumerate(grid_144[:56])
    }
    # Jeroen.nl forecast reveals a deep cheap valley overnight tomorrow (01:00..06:00,
    # slots 60..80) at -0.02 €/kWh vs 0.28 €/kWh rest of tomorrow.
    jeroen_forecast = {
        ts: (-0.02 if 60 <= idx < 80 else (0.34 if idx < 56 else 0.28))
        for idx, ts in enumerate(grid_144)
    }
    weather_40h = _make_weather_anchors(
        t0, 40, t_out_c=8.5, rh_pct=78.0, cloud_cover_frac=0.9, condition="cloudy"
    )

    cache_with_jeroen = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh=epex_today,
        epex_resolution="quarter",
        epex_fetched_utc=t0 - 3600,
        price_forecast_eur_kwh=jeroen_forecast,
        price_forecast_fetched_utc=t0 - 1800,
        weather_anchors=weather_40h,
        weather_fetched_utc=t0,
        solar_wh_by_ts={t0 + h * 3600: 0.0 for h in range(40)},
        solar_period_s=3600,
        solar_fetched_utc=t0,
    )
    cache_epex_only = replace(
        cache_with_jeroen,
        price_forecast_eur_kwh={},
        price_forecast_fetched_utc=None,
    )

    # Real DigitalTwinEngine seeded at charged morning slab that can coast today.
    eng = engine_mod.DigitalTwinEngine(params_wk=priors.DAY1_PRIORS_WK)
    wk_est = eng.zone_runtime("wk").estimator
    wk_est.state = contracts.ThermalState(t_air_c=19.7, t_floor_c=23.2, d_est_w=0.0)
    wk_est.initialized = True
    eng.hydraulics.t_floor_proxy_c["gang"] = 23.2
    eng._refresh_cached_snapshots()
    snap = eng.capture_planning_snapshot()

    opts = cc.UserPlannerOptions()
    mode = _make_mode(cc.SystemMode.SLIM)
    live_wk = {zones.ZoneKey.WK: _make_live_state(zones.ZoneKey.WK, t_air_c=19.7)}
    sched_ctx = schedule_projection.ScheduleContext(
        now_utc=t0,
        mode=mode,
        options=opts,
        live_states=live_wk,
        schedules_by_entity=_standard_schedules(),
    )
    dhw_live = cc.DhwLiveState(
        t_top_c=45.0,
        t_bot_c=41.0,
        t_ntc_c=43.0,
        top_fresh=True,
        ntc_fresh=True,
        threeway_valve="Room",
        sonoff_heater_on=False,
        wp_internal_heater_on=False,
        heishamon_dhw_target_c=52.0,
    )
    # Last DHW 8 h ago -> rolling 12..28 h window spans 14:00 today .. 06:00 tomorrow.
    dhw_rt = cc.DhwRuntimeState(last_dhw_completed_utc=t0 - 8 * 3600)

    def _run_pipeline(
        cache: cc.ForecastCacheSnapshot,
    ) -> tuple[cc.HorizonForecast, cc.DayPlan, dhw_planner.CombinedDhwCvPlan]:
        hf = forecast_horizon.build_horizon_forecast(cache, now_utc=t0)
        exog_wk, _ = exogenous_projection.project_horizon_exogenous(hf, snap)
        wk_sched = schedule_projection.build_wk_horizon_schedule(sched_ctx, hf)
        base_req = cc.PlanRequest(
            horizon=hf,
            exog_wk=exog_wk,
            wk_schedule=wk_sched,
            mode=mode,
            comfort_value_ct_per_c2h=25.0,
            options=opts,
        )
        cv_standalone = block_search.plan_blocks(snap, base_req)
        combined = dhw_planner.plan_dhw_and_cv(
            forecast=hf,
            twin=snap,
            dhw_live=dhw_live,
            dhw_rt=dhw_rt,
            mode=mode,
            options=opts,
            evaluate_cv=lambda dhw_slots: block_search.plan_blocks(
                snap, replace(base_req, dhw_reserved_slots=dhw_slots)
            ),
            now_utc=t0,
        )
        return hf, cv_standalone, combined

    hf_with, cv_with, combined_with = _run_pipeline(cache_with_jeroen)
    hf_ez, _cv_ez, combined_ez = _run_pipeline(cache_epex_only)

    assert len(hf_with.slots) == 144
    assert hf_with.covers_tomorrow is False
    assert hf_with.epex_settled_slots == 56
    assert hf_with.price_forecast_slots == 88
    assert len(hf_ez.slots) == 56

    # Standalone CV (`block_search`): skips expensive today and charges in tomorrow's
    # cheap Jeroen.nl valley (slots 60..80).
    assert cv_with.objective.feasible is True
    assert len(cv_with.blocks) >= 1
    assert all(not cv_with.slots[k].wp_active for k in range(56))
    assert any(60 <= blk.start_slot < 80 for blk in cv_with.blocks)

    # Coupled DHW + CV (`dhw_planner.plan_dhw_and_cv`): BOTH schedule into tomorrow's
    # cheap Jeroen.nl valley without overlapping (Room XOR Tank).
    assert combined_with.dhw_plan.action == "schedule_wp"
    assert combined_with.dhw_plan.block is not None
    dhw_blk = combined_with.dhw_plan.block
    assert 60 <= dhw_blk.start_slot < 80
    assert hf_with.slots[dhw_blk.start_slot].price_source == "jeroen_forecast"

    assert len(combined_with.day_plan.blocks) >= 1
    assert all(not combined_with.day_plan.slots[k].wp_active for k in range(56))
    assert any(60 <= blk.start_slot < 80 for blk in combined_with.day_plan.blocks)
    for k in range(dhw_blk.start_slot, dhw_blk.end_slot):
        assert combined_with.day_plan.slots[k].wp_active is False

    # Contrast: without Jeroen.nl overlay, DHW is blinded by the pre-14:00 cutoff and
    # schedules today at strictly higher cost.
    assert combined_ez.dhw_plan.action == "schedule_wp"
    assert combined_ez.dhw_plan.block is not None
    assert combined_ez.dhw_plan.block.start_slot < 56
    assert (
        hf_ez.slots[combined_ez.dhw_plan.block.start_slot].price_source
        == "epex_settled"
    )
    assert combined_with.dhw_plan.estimated_cost_eur is not None
    assert combined_ez.dhw_plan.estimated_cost_eur is not None
    assert (
        combined_with.dhw_plan.estimated_cost_eur
        < combined_ez.dhw_plan.estimated_cost_eur
    )
