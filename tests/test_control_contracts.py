"""Unit tests for domain control contracts, codecs, options, persistence & safety."""

from __future__ import annotations

import inspect
import json
import tomllib
from dataclasses import MISSING, FrozenInstanceError, fields, is_dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, get_args

import pytest

from custom_components.betonbatterij import const, house_config
from custom_components.betonbatterij.domain import (
    contracts,
    state_codec,
    time_utils,
)
from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain.twin import priors
from custom_components.betonbatterij.runtime import snapshot as bridge_snapshot
from tests.conftest import StubTwin


def _make_zone_snapshot(zone: contracts.ZoneId, ts_utc: int) -> contracts.ZoneSnapshot:
    """Builds a minimal valid twin `ZoneSnapshot` for `CoordinatorSnapshot`."""
    params = priors.DAY1_PRIORS_WK if zone == "wk" else priors.DAY1_PRIORS_KT
    return contracts.ZoneSnapshot(
        zone=zone,
        ts_utc=ts_utc,
        state=contracts.ThermalState(t_air_c=19.5, t_floor_c=22.4, d_est_w=12.0),
        t_surface_est_c=21.6,
        t_air_meas_c=19.5,
        t_floor_std_c=0.25,
        q_fh_now_w=1800.0 if zone == "wk" else 0.0,
        t_hindcast_6h_c=19.4,
        sensor_stale=False,
        open_window_active=False,
        stored_slab_energy_wh=14_500.0,
        params=params,
        rmse_6h_c=0.31,
    )


def _make_populated_runtime_state(t0: int) -> cc.RuntimePersistenceState:
    """Builds a populated runtime state covering all persisted sub-records."""
    t_exp = t0 + 36_000
    weekly_sched = cc.WeeklySchedule(
        days={0: (cc.TimeBlock(420, 1380),), 6: (cc.TimeBlock(480, 1380),)}
    )
    anchor = cc.WeatherAnchor(
        ts_utc=t0,
        t_out_c=5.4,
        v_wind_ms=3.2,
        rh_pct=82.0,
        rh_source="forecast",
        cloud_cover_frac=0.4,
        condition="partlycloudy",
    )
    mhi_cmd = cc.MhiAcCommand(
        hvac_mode="heat", target_temp_c=20.0, fan_mode="quiet", swing_mode="lowest"
    )
    return cc.RuntimePersistenceState(
        active_control=True,
        mode=cc.ModeState(
            system_mode=cc.SystemMode.SLIM,
            previous_non_away_mode=cc.SystemMode.SLIM,
            manual_summer_exit_utc=t0 - 1200,
            comfort_value_ct_per_c2h=30.0,
            away_started_utc=t0 - 86_400,
            t_out_72h_ring=((t0 - 900, 7.4), (t0, 7.3)),
        ),
        overrides=cc.OverrideState(
            zone_overrides=(
                cc.ManualTempOverride(cc.ZoneKey.WK, 21.0, t0, t_exp),
                cc.BoostOverride(cc.ZoneKey.WERKKAMER_1E, 20.5, t0 + 60, t_exp),
                cc.ManualOffOverride(cc.ZoneKey.LOGEERKAMER, t0 + 120, t_exp),
            ),
            mhi_override_until_utc=t_exp,
            mhi_last_sent_cmd=mhi_cmd,
            hybrid_last_fan_mode="quiet",
        ),
        dhw=cc.DhwRuntimeState(
            saved_dhw_target_c=52.0,
            last_dhw_completed_utc=t0 - 43_200,
            last_legionella_60c_utc=t0 - 172_800,
            dhw_hot_streak_s=300,
        ),
        execution=cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=t0 - 1800,
            harvest_stopped_utc=t0 - 3600,
            last_z1_write_utc=t0 - 1800,
            last_z1_target_c=30,
            eeprom_write_timestamps_24h=(t0 - 14_400, t0 - 1800),
        ),
        forecast_cache=cc.ForecastCacheSnapshot(
            epex_prices_eur_kwh={t0: 0.0642, t0 + 900: 0.0590},
            epex_resolution="quarter",
            epex_fetched_utc=t0 - 600,
            price_forecast_eur_kwh={t0 + 1800: 0.0725, t0 + 2700: -0.0120},
            price_forecast_fetched_utc=t0 - 180,
            price_forecast_rate_limit_reset_utc=t0 + 43_200,
            weather_anchors=(anchor,),
            weather_fetched_utc=t0 - 300,
            solar_wh_by_ts={t0: 300.0},
            solar_period_s=900,
            solar_fetched_utc=t0 - 300,
            schedules_by_entity={"schedule.woonkamer": weekly_sched},
        ),
        kpi=cc.KpiState(
            today=cc.KpiDayRecord(
                day_local="2026-11-28",
                epex_weighted_num=14.8,
                epex_weighted_den=2.0,
                epex_price_sum_ct=44.8,
                epex_price_count=4,
                starts_today=2,
                comfort_hits_by_zone={cc.ZoneKey.WK: 47, cc.ZoneKey.KANTOOR: 16},
                comfort_total_by_zone={cc.ZoneKey.WK: 48, cc.ZoneKey.KANTOOR: 16},
            ),
            history_7d=(cc.KpiDayRecord(day_local="2026-11-27", starts_today=1),),
            last_valid_epex_weighted_ct_kwh=7.4,
            last_ops_counter=1024,
            last_epex_quarter_utc=t0,
            last_comfort_quarter_utc=t0,
        ),
    )


# ============================================================================
# 1. Enum & Dataclass Structural Invariants and JSON Sanitization
# ============================================================================


def test_contract_strenums_roundtrip_as_json_strings() -> None:
    """Verifies every contract `StrEnum` serializes and round-trips via JSON."""
    discovered: list[type[StrEnum]] = [
        obj
        for _, obj in inspect.getmembers(cc, inspect.isclass)
        if issubclass(obj, StrEnum) and obj.__module__ == cc.__name__
    ]
    assert discovered

    all_enums: list[type[StrEnum]] = [*discovered, cc.ZoneKey, cc.ZoneArchetype]
    for enum_cls in all_enums:
        assert len(enum_cls) > 0
        for member in enum_cls:
            assert isinstance(member, str)
            assert str(member) == member.value
            assert enum_cls(json.loads(json.dumps(member))) is member


def test_all_contract_dataclasses_are_frozen_and_slotted() -> None:
    """Verifies every contract dataclass is frozen, slotted, and has no `__dict__`."""
    discovered: list[Any] = [
        obj
        for _, obj in inspect.getmembers(cc, inspect.isclass)
        if is_dataclass(obj) and obj.__module__ == cc.__name__
    ]
    assert discovered

    for cls in (*discovered, bridge_snapshot.CoordinatorSnapshot):
        assert cls.__dataclass_params__.frozen is True, f"{cls.__name__} not frozen"
        assert hasattr(cls, "__slots__"), f"{cls.__name__} missing slots=True"

        inst: Any = object.__new__(cls)
        assert not hasattr(inst, "__dict__"), f"{cls.__name__} has __dict__"

        cls_fields = fields(cls)
        if cls_fields:
            with pytest.raises(FrozenInstanceError):
                setattr(inst, cls_fields[0].name, None)
        else:
            with pytest.raises((FrozenInstanceError, AttributeError)):
                inst._dummy = 1
            with pytest.raises((FrozenInstanceError, AttributeError)):
                delattr(inst, "_dummy")


def test_to_jsonable_sanitizes_nonfinite_enums_sets_and_dataclasses() -> None:
    """Verifies strict `allow_nan=False` JSON conversion across supported types."""
    sample = {
        "nan": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "enum_val": cc.SystemMode.SLIM,
        "enum_map": {cc.ZoneKey.WK: 19.5, cc.ZoneKey.KANTOOR: float("nan")},
        "sorted_set": {"b", "a"},
        "sorted_frozenset": frozenset({cc.ZoneKey.WK, cc.ZoneKey.BADKAMER}),
        "tuple_vals": (True, 1, None, 2.5),
        "empty_dc": cc.ManualOff(),
        "nested_dc": cc.ActiveTarget(
            t_set_c=19.5,
            t_comfort_day_c=19.5,
            source=cc.SetpointSource.SCHEDULE_ACTIVE,
            reason=cc.ReasonCode.SCHEDULE_ACTIVE,
            flex_margin_c=1.5,
        ),
    }

    encoded = cc.to_jsonable(sample)
    decoded = json.loads(json.dumps(encoded, allow_nan=False))

    assert decoded["nan"] is None
    assert decoded["pos_inf"] is None
    assert decoded["neg_inf"] is None
    assert decoded["enum_val"] == "slim"
    assert decoded["enum_map"] == {"wk": 19.5, "kantoor": None}
    assert decoded["sorted_set"] == ["a", "b"]
    assert decoded["sorted_frozenset"] == ["badkamer", "wk"]
    assert decoded["tuple_vals"] == [True, 1, None, 2.5]
    assert decoded["empty_dc"] == {}
    assert set(decoded["nested_dc"].keys()) == {f.name for f in fields(cc.ActiveTarget)}


# ============================================================================
# 2. Sum-Types: ZoneDemand & ZoneOverride
# ============================================================================


def test_zone_demand_and_zone_override_sum_types() -> None:
    """Verifies `ZoneDemand` and `ZoneOverride` sum-types, properties, and codec."""
    assert set(get_args(cc.ZoneDemand)) == {
        cc.GlobalStop,
        cc.SensorLockout,
        cc.ManualOff,
        cc.ActiveTarget,
    }
    assert set(get_args(cc.ZoneOverride)) == {
        cc.ManualTempOverride,
        cc.BoostOverride,
        cc.ManualOffOverride,
    }

    assert fields(cc.ManualOff) == ()
    assert cc.ManualOff() == cc.ManualOff()

    tgt = cc.ActiveTarget(
        t_set_c=19.5,
        t_comfort_day_c=19.5,
        source=cc.SetpointSource.SCHEDULE_ACTIVE,
        reason=cc.ReasonCode.SCHEDULE_ACTIVE,
    )
    assert tgt.flex_margin_c == pytest.approx(0.0)
    assert tgt.preheat_urgent is False
    assert tgt.preheat_bundled_window is False
    assert tgt.is_boost is False
    assert tgt.is_override is False
    assert tgt.override_until_utc is None
    assert replace(tgt, flex_margin_c=1.5).flex_margin_c == pytest.approx(1.5)

    # `is_boost` and `is_override` are derived `@property`s, not init fields.
    tgt_field_names = {f.name for f in fields(cc.ActiveTarget)}
    assert "is_boost" not in tgt_field_names
    assert "is_override" not in tgt_field_names
    tgt_boost = replace(
        tgt,
        t_set_c=21.0,
        source=cc.SetpointSource.BOOST,
        reason=cc.ReasonCode.BOOST_ACTIVE,
    )
    tgt_ovr = replace(
        tgt,
        t_set_c=20.5,
        source=cc.SetpointSource.OVERRIDE,
        reason=cc.ReasonCode.MANUAL_OVERRIDE,
    )
    assert tgt_boost.is_boost is True
    assert tgt_boost.is_override is False
    assert tgt_ovr.is_override is True
    assert tgt_ovr.is_boost is False

    t0, t_exp = 1_764_288_000, 1_764_324_000
    ov_temp = cc.ManualTempOverride(cc.ZoneKey.WK, 21.5, t0, t_exp)
    ov_boost = cc.BoostOverride(cc.ZoneKey.WERKKAMER_1E, 20.0, t0 + 10, t_exp)
    ov_off = cc.ManualOffOverride(cc.ZoneKey.LOGEERKAMER, t0 + 20, t_exp)
    assert (ov_temp.kind, ov_boost.kind, ov_off.kind) == ("temp", "boost", "off")

    # Hydrates all 3 canonical kinds while dropping malformed items.
    restored = state_codec.decode_runtime_state(
        {
            "overrides": {
                "zone_overrides": [
                    cc.to_jsonable(ov_temp),
                    cc.to_jsonable(ov_boost),
                    cc.to_jsonable(ov_off),
                    {"zone_key": "badkamer", "kind": "off", "set_at_utc": t0},
                    {
                        "zone_key": "unknown_room",
                        "kind": "off",
                        "set_at_utc": t0,
                        "expires_at_utc": t_exp,
                    },
                    {
                        "zone_key": "wk",
                        "kind": "temp",
                        "set_at_utc": t0,
                        "expires_at_utc": t_exp,
                    },
                ]
            }
        }
    )
    assert restored.overrides.zone_overrides == (ov_temp, ov_boost, ov_off)


# ============================================================================
# 3. WeeklySchedule & ForecastCacheSnapshot Decoding
# ============================================================================


def test_weekly_schedule_decode_active_intervals_and_forecast_cache() -> None:
    """Verifies schedule decoding, half-open intervals, and forecast cache clamping."""
    assert state_codec.decode_weekly_schedule(None).is_empty is True
    assert state_codec.decode_weekly_schedule({}).is_empty is True

    ha_raw = {
        "monday": [
            {"from": "18:00:00", "to": "23:59:59"},
            {"from": "07:00:00", "to": "09:30:00"},
            {"from": "10:00:00", "to": "09:00:00"},  # inverted -> dropped
        ],
        "tue": [(540, 1020), (420, 480)],
        "sunday": [{"from": "20:00:00", "to": "00:00:00"}],
        "sat": [{"from": "08:00", "to": "24:00:00"}],
        "bogus_day": [{"from": "07:00:00", "to": "08:00:00"}],
    }
    ws = state_codec.decode_weekly_schedule(ha_raw)
    assert ws.is_empty is False
    assert ws.days[0] == (cc.TimeBlock(420, 570), cc.TimeBlock(1080, 1440))
    assert ws.days[1] == (cc.TimeBlock(420, 480), cc.TimeBlock(540, 1020))
    assert ws.days[5] == (cc.TimeBlock(480, 1440),)
    assert ws.days[6] == (cc.TimeBlock(1200, 1440),)
    assert 3 not in ws.days

    # Half-open `[start_min, end_min)` interval semantics.
    assert ws.is_active_at(0, 419) is False
    assert ws.is_active_at(0, 420) is True
    assert ws.is_active_at(0, 569) is True
    assert ws.is_active_at(0, 570) is False
    assert ws.is_active_at(0, 1439) is True

    # JSON round-trip via `{"days": ...}` wrapper.
    encoded = json.loads(json.dumps(cc.to_jsonable(ws), allow_nan=False))
    assert state_codec.decode_weekly_schedule(encoded) == ws

    # WeatherAnchor + ForecastCacheSnapshot hydration, filtering & round-trip.
    t0 = 1_764_288_000
    cache = state_codec.decode_forecast_cache(
        {
            "epex_prices_eur_kwh": {str(t0): 0.08, str(t0 + 900): float("nan")},
            "price_forecast_eur_kwh": {
                str(t0 + 1800): 0.075,
                str(t0 + 2700): -0.015,
                str(t0 + 3600): float("nan"),
                str(t0 + 4500): float("inf"),
                "not_a_ts": 0.12,
                str(t0 + 5400): True,
            },
            "price_forecast_fetched_utc": t0 - 120,
            "price_forecast_rate_limit_reset_utc": str(t0 + 21_600),
            "weather_anchors": [
                {
                    "ts_utc": t0,
                    "t_out_c": 6.5,
                    "v_wind_ms": -2.0,
                    "rh_pct": 84.0,
                    "rh_source": "forecast",
                    "cloud_cover_frac": 1.4,
                    "condition": "cloudy",
                },
                {
                    "ts_utc": t0 + 3600,
                    "t_out_c": float("inf"),
                    "v_wind_ms": 3.0,
                    "cloud_cover_frac": 0.5,
                },
            ],
            "solar_wh_by_ts": {str(t0): 250.0},
            "solar_period_s": 0,
            "schedules_by_entity": {"schedule.woonkamer": encoded},
        }
    )
    assert cache is not None
    assert cache.epex_prices_eur_kwh == {t0: 0.08}
    assert cache.price_forecast_eur_kwh == {t0 + 1800: 0.075, t0 + 2700: -0.015}
    assert cache.price_forecast_fetched_utc == t0 - 120
    assert cache.price_forecast_rate_limit_reset_utc == t0 + 21_600
    assert cache.solar_period_s == 3600
    assert cache.weather_anchors == (
        cc.WeatherAnchor(
            ts_utc=t0,
            t_out_c=6.5,
            v_wind_ms=0.0,
            rh_pct=84.0,
            rh_source="forecast",
            cloud_cover_frac=1.0,
            condition="cloudy",
        ),
    )
    assert cache.schedules_by_entity["schedule.woonkamer"] == ws

    # Strict JSON round-trip of ForecastCacheSnapshot and invalid int filtering.
    cache_json = json.loads(json.dumps(cache.to_dict(), allow_nan=False))
    assert state_codec.decode_forecast_cache(cache_json) == cache
    bad_meta = state_codec.decode_forecast_cache(
        {
            "price_forecast_fetched_utc": True,
            "price_forecast_rate_limit_reset_utc": 12.5,
        }
    )
    assert bad_meta is not None
    assert bad_meta.price_forecast_fetched_utc is None
    assert bad_meta.price_forecast_rate_limit_reset_utc is None

    # ForecastSlot.price_source default and HorizonForecast slot-source counts.
    default_slot = cc.ForecastSlot(
        ts_utc=t0,
        p_kaal_eur_kwh=0.08,
        t_out_c=6.5,
        v_wind_ms=2.0,
        rh_out_pct=80.0,
        rh_source="forecast",
        p_pv_forecast_w=0.0,
        solar_source="forecast_solar",
        cloud_cover_frac=0.5,
    )
    assert default_slot.price_source == "epex_settled"
    forecast_slot = replace(
        default_slot, ts_utc=t0 + 900, price_source="jeroen_forecast"
    )
    assert forecast_slot.price_source == "jeroen_forecast"

    default_horizon = cc.HorizonForecast(
        t0_utc=t0,
        slots=(default_slot,),
        quality=cc.ForecastQuality.FULL,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=True,
    )
    assert default_horizon.epex_settled_slots == 0
    assert default_horizon.price_forecast_slots == 0
    mixed_horizon = cc.HorizonForecast(
        t0_utc=t0,
        slots=(default_slot, forecast_slot),
        quality=cc.ForecastQuality.FULL,
        epex_resolution="quarter",
        covers_tomorrow=False,
        has_live_epex_prices=True,
        epex_settled_slots=1,
        price_forecast_slots=1,
    )
    assert mixed_horizon.epex_settled_slots == 1
    assert mixed_horizon.price_forecast_slots == 1


# ============================================================================
# 4. ControlIntent Room XOR Tank, ZoneIntent.hvac_action & Pure Helpers
# ============================================================================


def test_control_intent_room_xor_tank_and_zone_intent_hvac_action() -> None:
    """Verifies Room XOR Tank `ValueError` and `ZoneIntent.hvac_action`."""
    t0 = 1_764_288_000
    mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    ac = cc.OfficeAcIntent(cc.OfficeMode.OFF, "off", None, "quiet")

    def _make_intent(*, cv: bool, dhw: bool) -> cc.ControlIntent:
        return cc.ControlIntent(
            generated_utc=t0,
            mode=mode,
            cv_run_requested=cv,
            t_sup_target_c=30 if cv else None,
            dhw_run_requested=dhw,
            dhw_force_pulse=False,
            dhw_target_temp_c=52 if dhw else None,
            legionella_heater_requested=False,
            buffer_harvesting_allowed=not dhw,
            summer_exercise_requested=False,
            zone_intents={},
            office_ac_intent=ac,
        )

    assert _make_intent(cv=True, dhw=False).cv_run_requested is True
    assert _make_intent(cv=False, dhw=True).dhw_run_requested is True
    assert _make_intent(cv=False, dhw=False).cv_run_requested is False
    with pytest.raises(ValueError, match="Room XOR Tank"):
        _make_intent(cv=True, dhw=True)

    def _zi(
        kind: cc.ValveIntentKind,
        *,
        valve_open: bool,
        reason: cc.ReasonCode,
    ) -> cc.ZoneIntent:
        return cc.ZoneIntent(
            zone_key=cc.ZoneKey.WK,
            kind=kind,
            valve_open=valve_open,
            t_set_display_c=19.5 if valve_open else None,
            t_set_internal_c=19.5 if valve_open else None,
            reason=reason,
        )

    assert (
        _zi(
            cc.ValveIntentKind.OFF, valve_open=False, reason=cc.ReasonCode.SUMMER
        ).hvac_action
        == "off"
    )
    assert (
        _zi(
            cc.ValveIntentKind.OFF, valve_open=False, reason=cc.ReasonCode.MANUAL_OFF
        ).hvac_action
        == "off"
    )
    assert (
        _zi(
            cc.ValveIntentKind.OFF, valve_open=False, reason=cc.ReasonCode.ON_TARGET
        ).hvac_action
        == "idle"
    )
    assert (
        _zi(
            cc.ValveIntentKind.PREHEAT_EPEX,
            valve_open=True,
            reason=cc.ReasonCode.EPEX_CHARGING,
        ).hvac_action
        == "preheating"
    )
    assert (
        _zi(
            cc.ValveIntentKind.PRIMARY_DEMAND,
            valve_open=True,
            reason=cc.ReasonCode.PRIMARY_DEMAND,
        ).hvac_action
        == "heating"
    )


def test_pure_contract_helpers_blocks_2300_and_office_preheat_lead_time() -> None:
    """Verifies block slot spans, 23:00 rollover, and twin-only AC preheat lead."""
    assert cc.HeatingBlock(start_slot=2, end_slot=10, t_sup_c=30).n_slots == 8
    assert cc.HeatingBlock(start_slot=10, end_slot=6, t_sup_c=30).n_slots == 0
    assert cc.ScheduledBlock(4, 8, 3600, 7200).n_slots == 4
    assert cc.ScheduledBlock(8, 4, 7200, 3600).n_slots == 0

    assert cc.compute_next_2300_local_utc is time_utils.compute_next_2300_local_utc
    before_23 = int(datetime(2026, 1, 15, 20, 0, tzinfo=UTC).timestamp())
    at_23 = int(datetime(2026, 1, 15, 22, 0, tzinfo=UTC).timestamp())  # 23:00 CET
    next_day_23 = int(datetime(2026, 1, 16, 22, 0, tzinfo=UTC).timestamp())
    assert cc.compute_next_2300_local_utc(before_23) == at_23
    assert cc.compute_next_2300_local_utc(at_23) == next_day_23

    # Twin-only AC preheat lead: 5-min substeps over 4 15-min slots, 600 W,
    # +10 min margin rounded up to 15-min steps, clamped to [15, 60] min.
    class _OfficeLeadTwin(StubTwin):
        def __init__(self, lead_min: int, *, reachable: bool = True) -> None:
            super().__init__()
            self.lead_min = lead_min
            self.reachable = reachable
            self.last_kwargs: dict[str, Any] = {}

        def estimate_preheat_lead_time(
            self, *args: Any, **kwargs: Any
        ) -> contracts.PreheatEstimate:
            del args
            self.last_kwargs = kwargs
            return contracts.PreheatEstimate(
                reachable=self.reachable,
                lead_time_min=self.lead_min,
                predicted_t_air_end_c=float(kwargs["target_temp_c"]),
                predicted_t_floor_end_c=20.0,
                total_thermal_energy_kwh=0.5,
            )

    exog_slots = tuple(contracts.ExogenousStepInput(t_out_c=float(i)) for i in range(6))
    office_twin = _OfficeLeadTwin(lead_min=20)
    lead_min = cc.estimate_office_ac_preheat_lead_time_min(
        twin=office_twin,
        t_air_c=17.5,
        target_temp_c=20.0,
        exog_kt=exog_slots,
    )
    assert lead_min == 30
    assert len(office_twin.last_kwargs["exog_forecast"]) == 12
    assert office_twin.last_kwargs["p_el_ac_w"] == 600.0
    assert office_twin.last_kwargs["dt_s"] == 300.0

    office_twin.lead_min = 5
    assert (
        cc.estimate_office_ac_preheat_lead_time_min(
            twin=office_twin, t_air_c=17.5, target_temp_c=20.0, exog_kt=exog_slots
        )
        == 15
    )
    office_twin.reachable = False
    office_twin.lead_min = 30
    assert (
        cc.estimate_office_ac_preheat_lead_time_min(
            twin=office_twin, t_air_c=16.0, target_temp_c=20.0, exog_kt=exog_slots[:2]
        )
        == 60
    )
    assert (
        cc.estimate_office_ac_preheat_lead_time_min(
            twin=office_twin, t_air_c=20.0, target_temp_c=20.0, exog_kt=()
        )
        == 0
    )
    with pytest.raises(ValueError, match="exog_kt"):
        cc.estimate_office_ac_preheat_lead_time_min(
            twin=office_twin, t_air_c=18.0, target_temp_c=20.0, exog_kt=()
        )


# ============================================================================
# 5. Planner Options Decoding, Flex Margins & Legacy Bathroom Migration
# ============================================================================


def test_decode_planner_options_flex_margin_clamping_alias_and_goal_fallback() -> None:
    """Verifies Day-1 flex margins, clamping, `zone_settings` alias, & goal fallback."""
    opt_fields = {f.name for f in fields(cc.UserPlannerOptions)}
    for excluded in (
        "comfort_value_ct_per_c2h",
        "auto_calibrate",
        "dhw_control_strategy",
        "flow_cap_enabled",
        "bathroom_bonus_delta_c",
    ):
        assert excluded not in opt_fields
    zp_fields = {f.name for f in fields(cc.ZoneProfile)}
    assert "flex_margin_c" in zp_fields
    assert "bathroom_bonus_enabled" not in zp_fields
    assert "bathroom_bonus_delta_c" not in zp_fields

    defaults = state_codec.decode_planner_options(None)
    dp = defaults.zone_profiles
    assert defaults.optimization_goal is cc.OptimizationGoal.EPEX
    assert set(dp.keys()) == set(cc.CANONICAL_ZONE_KEYS)
    assert dp[cc.ZoneKey.WK].use_workday is False
    assert dp[cc.ZoneKey.KANTOOR].use_workday is True
    assert dp[cc.ZoneKey.WERKKAMER_1E].use_workday is True
    assert dp[cc.ZoneKey.SLAAPKAMER].has_schedule is False
    assert dp[cc.ZoneKey.WK].has_schedule is True

    expected_flex_defaults: dict[cc.ZoneKey, float] = {
        cc.ZoneKey.WK: 1.5,
        cc.ZoneKey.SLAAPKAMER: 1.0,
        cc.ZoneKey.BADKAMER: 1.5,
        cc.ZoneKey.WERKKAMER_1E: 0.5,
        cc.ZoneKey.KAMER_1E_MIDDEN: 0.5,
        cc.ZoneKey.KAMER_1E_ZUID: 0.5,
        cc.ZoneKey.KANTOOR: 0.5,
        cc.ZoneKey.BADKAMER_BOVEN: 1.5,
        cc.ZoneKey.LOGEERKAMER: 0.0,
    }
    assert set(expected_flex_defaults) == set(cc.CANONICAL_ZONE_KEYS)
    for zk, expected_margin in expected_flex_defaults.items():
        assert dp[zk].flex_margin_c == pytest.approx(expected_margin)
        assert defaults.zone_flex_margin_c(zk) == pytest.approx(expected_margin)

    # `zone_flex_margin_c` clamps negative values to 0.0 and falls back to registry.
    sparse_opts = cc.UserPlannerOptions(
        zone_profiles={
            cc.ZoneKey.WK: replace(dp[cc.ZoneKey.WK], flex_margin_c=-0.8),
            cc.ZoneKey.KANTOOR: replace(dp[cc.ZoneKey.KANTOOR], flex_margin_c=2.2),
        }
    )
    assert sparse_opts.zone_flex_margin_c(cc.ZoneKey.WK) == pytest.approx(0.0)
    assert sparse_opts.zone_flex_margin_c(cc.ZoneKey.KANTOOR) == pytest.approx(2.2)
    assert sparse_opts.zone_flex_margin_c(cc.ZoneKey.BADKAMER) == pytest.approx(1.5)
    assert sparse_opts.zone_flex_margin_c(cc.ZoneKey.LOGEERKAMER) == pytest.approx(0.0)

    inline_only = cc.ZoneProfile(
        zone_key=cc.ZoneKey.SLAAPKAMER,
        comfort_temp_c=19.0,
        inactive_temp_c=17.0,
        away_temp_c=15.5,
        weekly_schedule=cc.WeeklySchedule(days={0: (cc.TimeBlock(420, 480),)}),
    )
    assert inline_only.has_schedule is True
    assert inline_only.flex_margin_c == pytest.approx(0.0)

    # `[0.0, 2.5]` clamping, `zone_settings` alias, and runtime-owned keys ignored.
    custom = state_codec.decode_planner_options(
        {
            "comfort_value_ct_per_c2h": 85.0,
            "auto_calibrate": False,
            const.CONF_SUMMER_ENTER_C: 16.5,
            "t_sup_min_c": 18,  # clamped to >= 20
            "t_sup_max_c": 19,  # clamped to >= t_sup_min_c (20)
            "eeprom_daily_cap": 0,  # clamped to >= 1
            "zone_settings": {
                "wk": {"comfort_temp_c": 20.0, "flex_margin_c": 4.5},  # -> 2.5
                "slaapkamer": {
                    "flex_margin_c": -0.7,  # -> 0.0
                    "preheat_rate_c_per_h": -1.0,  # falls back to 0.45
                },
                "badkamer": {"flex_margin_c": float("nan")},  # falls back to 1.5
                "werkkamer_1e": {
                    "flex_margin_c": 1.2,
                    "preheat_rate_c_per_h": 0.55,
                    "preheat_dead_time_min": 45,
                },
                "logeerkamer": {"flex_margin_c": 0.0},
            },
        }
    )
    zp = custom.zone_profiles
    assert zp[cc.ZoneKey.WK].comfort_temp_c == pytest.approx(20.0)
    assert zp[cc.ZoneKey.WK].flex_margin_c == pytest.approx(2.5)
    assert zp[cc.ZoneKey.SLAAPKAMER].flex_margin_c == pytest.approx(0.0)
    assert zp[cc.ZoneKey.SLAAPKAMER].preheat_rate_c_per_h == pytest.approx(0.45)
    assert zp[cc.ZoneKey.BADKAMER].flex_margin_c == pytest.approx(1.5)
    assert zp[cc.ZoneKey.WERKKAMER_1E].flex_margin_c == pytest.approx(1.2)
    assert zp[cc.ZoneKey.WERKKAMER_1E].preheat_rate_c_per_h == pytest.approx(0.55)
    assert zp[cc.ZoneKey.WERKKAMER_1E].preheat_dead_time_min == 45
    assert zp[cc.ZoneKey.LOGEERKAMER].flex_margin_c == pytest.approx(0.0)
    assert custom.t_sup_min_c == 20
    assert custom.t_sup_max_c == 20
    assert custom.eeprom_daily_cap == 1
    assert custom.summer_enter_72h_c == pytest.approx(16.5)

    # `zone_profiles` takes precedence over legacy `zone_settings` when both present.
    both_keys = state_codec.decode_planner_options(
        {
            "zone_profiles": {"wk": {"flex_margin_c": 2.2}},
            "zone_settings": {"wk": {"flex_margin_c": 0.4}},
        }
    )
    assert both_keys.zone_flex_margin_c(cc.ZoneKey.WK) == pytest.approx(2.2)

    json.dumps(custom.to_dict(), allow_nan=False)

    for raw_goal, expected_goal in (
        ("kwh", cc.OptimizationGoal.KWH),
        ("epex", cc.OptimizationGoal.EPEX),
        ("unknown_goal", cc.OptimizationGoal.EPEX),
    ):
        assert (
            state_codec.decode_planner_options(
                {"optimization_goal": raw_goal}
            ).optimization_goal
            is expected_goal
        )


def test_decode_planner_options_flex_margin_clamping() -> None:
    """Verifies per-zone `flex_margin_c` clamps to `[0.0, MAX_FLEX_MARGIN_C]`."""
    decoded = state_codec.decode_planner_options(
        {
            "zone_profiles": {
                "wk": {"flex_margin_c": 4.0},
                "badkamer": {"flex_margin_c": -0.5},
                "slaapkamer": {"flex_margin_c": 1.8},
            }
        }
    )
    assert decoded.zone_flex_margin_c(cc.ZoneKey.WK) == pytest.approx(
        cc.MAX_FLEX_MARGIN_C
    )
    assert decoded.zone_flex_margin_c(cc.ZoneKey.BADKAMER) == pytest.approx(0.0)
    assert decoded.zone_flex_margin_c(cc.ZoneKey.SLAAPKAMER) == pytest.approx(1.8)
    assert decoded.zone_flex_margin_c(cc.ZoneKey.LOGEERKAMER) == pytest.approx(0.0)


# ============================================================================
# 6. RuntimePersistenceState Round-Trip, NaN/Inf & Fail-Safe active_control
# ============================================================================


def test_runtime_persistence_roundtrip_nan_sanitization_and_failsafe() -> None:
    """Verifies runtime state round-trip, NaN/Inf guards, migrations, & fail-safe."""
    rt_default = cc.RuntimePersistenceState()
    assert rt_default.active_control is False
    assert rt_default.mode.system_mode is cc.SystemMode.SLIM
    assert rt_default.execution.wp_currently_running is False
    assert rt_default.execution.harvest_stopped_utc is None

    rt_orig = _make_populated_runtime_state(1_764_288_000)
    raw_json = json.dumps(rt_orig.to_dict(), allow_nan=False)
    assert state_codec.decode_runtime_state(json.loads(raw_json)) == rt_orig

    # Legacy `"basis"` mode & removed `previous_heating_mode` hydrate safely.
    legacy_basis = state_codec.decode_runtime_state(
        {
            "active_control": True,
            "mode": {
                "system_mode": "basis",
                "previous_non_away_mode": "basis",
                "previous_heating_mode": "basis",
            },
        }
    )
    assert legacy_basis.active_control is True
    assert legacy_basis.mode.system_mode is cc.SystemMode.SLIM
    assert legacy_basis.mode.previous_non_away_mode is cc.SystemMode.SLIM

    # Removed DHW watchdog keys are gracefully ignored on hydration.
    legacy_dhw = state_codec.decode_runtime_state(
        {
            "active_control": True,
            "dhw": {
                "saved_dhw_target_c": 52.0,
                "last_dhw_completed_utc": 1_764_200_000,
                "last_legionella_60c_utc": 1_764_100_000,
                "legionella_owned_by_bb": True,
                "legionella_above_60c_s": 180,
                "legionella_session_latched": True,
                "dhw_hot_streak_s": 240,
                "sonoff_started_utc": 1_764_280_000,
                "sonoff_run_elapsed_s": 5400,
                "legionella_watchdog_fault": True,
                "legionella_lockout_until_utc": 1_764_323_200,
            },
        }
    )
    assert legacy_dhw.active_control is True
    assert legacy_dhw.dhw == cc.DhwRuntimeState(
        saved_dhw_target_c=52.0,
        last_dhw_completed_utc=1_764_200_000,
        last_legionella_60c_utc=1_764_100_000,
        legionella_owned_by_bb=True,
        legionella_above_60c_s=180,
        legionella_session_latched=True,
        dhw_hot_streak_s=240,
    )

    # NaN / Inf in memory sanitizes to strict JSON (`None`) and hydrates cleanly.
    rt_nonfinite = cc.RuntimePersistenceState(
        active_control=True,
        mode=cc.ModeState(
            comfort_value_ct_per_c2h=float("nan"),
            t_out_72h_ring=((1000, 6.5), (1900, float("inf")), (2800, float("-inf"))),
        ),
        kpi=cc.KpiState(
            today=cc.KpiDayRecord(
                day_local="2026-11-28",
                epex_weighted_num=float("nan"),
                starts_today=3,
            ),
            last_valid_epex_weighted_ct_kwh=float("inf"),
        ),
    )
    sanitized_json = json.dumps(rt_nonfinite.to_dict(), allow_nan=False)
    rt_clean = state_codec.decode_runtime_state(json.loads(sanitized_json))
    assert rt_clean.active_control is True
    assert rt_clean.mode.comfort_value_ct_per_c2h == pytest.approx(25.0)
    assert rt_clean.mode.t_out_72h_ring == ((1000, 6.5),)
    assert rt_clean.kpi.today.epex_weighted_num == pytest.approx(0.0)
    assert rt_clean.kpi.today.starts_today == 3
    assert rt_clean.kpi.last_valid_epex_weighted_ct_kwh is None

    # Fail-safe invariant: empty, None, or non-bool active_control ALWAYS becomes False.
    for bad_raw in (
        None,
        {},
        {"active_control": "true"},
        {"active_control": 1},
        {"active_control": None},
    ):
        assert state_codec.decode_runtime_state(bad_raw).active_control is False

    corrupt = state_codec.decode_runtime_state(
        {
            "active_control": "not_a_bool",
            "mode": {
                "system_mode": "invalid_mode",
                "comfort_value_ct_per_c2h": float("nan"),
                "t_out_72h_ring": [["bad", 5.0], [100, float("inf")], [200, 8.5]],
            },
            "overrides": {
                "zone_overrides": [{"bad": "entry"}],
                "mhi_last_sent_cmd": {"hvac_mode": "cool"},
            },
            "dhw": {"dhw_hot_streak_s": -99},
            "execution": {
                "harvest_stopped_utc": "not_an_int",
                "eeprom_write_timestamps_24h": ["bad", 1234, True],
            },
            "kpi": {
                "today": {"starts_today": -4},
                "history_7d": [{"day_local": f"2026-11-{d:02d}"} for d in range(1, 12)],
            },
        }
    )
    assert corrupt.active_control is False
    assert corrupt.mode.system_mode is cc.SystemMode.SLIM
    assert corrupt.mode.comfort_value_ct_per_c2h == pytest.approx(25.0)
    assert corrupt.mode.t_out_72h_ring == ((200, 8.5),)
    assert corrupt.overrides.zone_overrides == ()
    assert corrupt.overrides.mhi_last_sent_cmd is None
    assert corrupt.dhw.dhw_hot_streak_s == 0
    assert corrupt.execution.wp_currently_running is False
    assert corrupt.execution.harvest_stopped_utc is None
    assert corrupt.execution.eeprom_write_timestamps_24h == (1234,)
    assert corrupt.kpi.today.starts_today == 0
    assert len(corrupt.kpi.history_7d) == 7
    assert corrupt.kpi.history_7d[0].day_local == "2026-11-05"


def _assert_field_parity(
    orig: Any, decoded: Any, *, baseline: Any | None = None
) -> None:
    """Assert every dataclass field is non-default on `orig` and matches `decoded`."""
    cls = type(orig)
    assert type(decoded) is cls
    for f in fields(cls):
        orig_val, dec_val = getattr(orig, f.name), getattr(decoded, f.name)
        assert dec_val == orig_val, (
            f"{cls.__name__}.{f.name}: {dec_val!r} != {orig_val!r}"
        )
        if not f.init:
            continue
        if baseline is not None and f.name != "zone_key":
            assert orig_val != getattr(baseline, f.name), (
                f"{cls.__name__}.{f.name} equals baseline"
            )
        if f.default is not MISSING:
            assert orig_val != f.default, f"{cls.__name__}.{f.name} equals default"
        elif f.default_factory is not MISSING:
            assert orig_val != f.default_factory(), (
                f"{cls.__name__}.{f.name} equals default_factory"
            )


def test_state_codec_field_parity_roundtrip() -> None:
    """Ensure every persisted/decoded dataclass field survives JSON round-trip."""
    t0 = 1_764_288_000
    weekly = cc.WeeklySchedule(days={0: (cc.TimeBlock(420, 1320),)})
    anchor = cc.WeatherAnchor(t0, 5.4, 3.2, 82.0, "forecast", 0.4, "partlycloudy")
    cache = cc.ForecastCacheSnapshot(
        epex_prices_eur_kwh={t0: 0.0642, t0 + 900: 0.059},
        epex_resolution="hour_expanded",
        epex_fetched_utc=t0 - 600,
        price_forecast_eur_kwh={t0 + 1800: 0.0725, t0 + 2700: -0.015},
        price_forecast_fetched_utc=t0 - 180,
        price_forecast_rate_limit_reset_utc=t0 + 43_200,
        weather_anchors=(anchor,),
        weather_fetched_utc=t0 - 300,
        solar_wh_by_ts={t0: 325.0},
        solar_period_s=900,
        solar_fetched_utc=t0 - 240,
        schedules_by_entity={"schedule.woonkamer": weekly},
    )
    mhi_cmd = cc.MhiAcCommand("heat", 20.5, "low", "lowest")
    overrides = (
        cc.ManualTempOverride(cc.ZoneKey.WK, 21.0, t0, t0 + 3600),
        cc.BoostOverride(cc.ZoneKey.WERKKAMER_1E, 20.5, t0 + 60, t0 + 7200),
        cc.ManualOffOverride(cc.ZoneKey.LOGEERKAMER, t0 + 120, t0 + 10_800),
    )
    kpi_day = cc.KpiDayRecord(
        day_local="2026-11-28",
        epex_weighted_num=14.8,
        epex_weighted_den=2.0,
        epex_price_sum_ct=44.8,
        epex_price_count=4,
        starts_today=2,
        comfort_hits_by_zone={cc.ZoneKey.WK: 47, cc.ZoneKey.KANTOOR: 15},
        comfort_total_by_zone={cc.ZoneKey.WK: 48, cc.ZoneKey.KANTOOR: 16},
    )
    kpi_prev = replace(kpi_day, day_local="2026-11-27", starts_today=1)
    rt = cc.RuntimePersistenceState(
        active_control=True,
        mode=cc.ModeState(
            system_mode=cc.SystemMode.AFWEZIG,
            previous_non_away_mode=cc.SystemMode.ZOMER,
            manual_summer_lock=True,
            manual_summer_exit_utc=t0 - 1200,
            comfort_value_ct_per_c2h=42.5,
            away_started_utc=t0 - 86_400,
            vacation_return_utc=t0 + 172_800,
            guests_active=True,
            guests_until_utc=t0 + 86_400,
            t_out_72h_ring=((t0 - 900, 7.4), (t0, 6.8)),
        ),
        overrides=cc.OverrideState(overrides, t0 + 7200, mhi_cmd, "medium"),
        dhw=cc.DhwRuntimeState(
            saved_dhw_target_c=53.5,
            last_dhw_completed_utc=t0 - 43_200,
            last_legionella_60c_utc=t0 - 172_800,
            legionella_owned_by_bb=True,
            legionella_above_60c_s=420,
            legionella_session_latched=True,
            dhw_hot_streak_s=360,
        ),
        execution=cc.ExecutionPersistenceState(
            wp_currently_running=True,
            run_started_utc=t0 - 1800,
            run_stopped_utc=t0 - 7200,
            harvest_started_utc=t0 - 5400,
            harvest_stopped_utc=t0 - 4800,
            defrost_ended_utc=t0 - 3600,
            last_z1_write_utc=t0 - 900,
            last_z1_target_c=31,
            last_summer_exercise_utc=t0 - 604_800,
            eeprom_write_timestamps_24h=(t0 - 14_400, t0 - 900),
        ),
        forecast_cache=cache,
        kpi=cc.KpiState(kpi_day, (kpi_prev,), 7.4, 1024, t0 - 900, t0),
    )
    rt_dec = state_codec.decode_runtime_state(
        json.loads(json.dumps(cc.to_jsonable(rt), allow_nan=False))
    )
    cache_dec = state_codec.decode_forecast_cache(
        json.loads(json.dumps(cc.to_jsonable(cache), allow_nan=False))
    )
    assert cache_dec is not None
    assert rt_dec.forecast_cache is not None
    for orig_obj, dec_obj in (
        (rt, rt_dec),
        (rt.mode, rt_dec.mode),
        (rt.overrides, rt_dec.overrides),
        (mhi_cmd, rt_dec.overrides.mhi_last_sent_cmd),
        (rt.dhw, rt_dec.dhw),
        (rt.execution, rt_dec.execution),
        (cache, cache_dec),
        (cache, rt_dec.forecast_cache),
        (anchor, cache_dec.weather_anchors[0]),
        (rt.kpi, rt_dec.kpi),
        (kpi_day, rt_dec.kpi.today),
        (kpi_prev, rt_dec.kpi.history_7d[0]),
        *zip(overrides, rt_dec.overrides.zone_overrides, strict=True),
    ):
        _assert_field_parity(orig_obj, dec_obj)

    wk_base = cc.default_zone_profiles()[cc.ZoneKey.WK]
    profiles = {
        **cc.default_zone_profiles(),
        cc.ZoneKey.WK: cc.ZoneProfile(
            zone_key=cc.ZoneKey.WK,
            comfort_temp_c=20.5,
            inactive_temp_c=18.0,
            away_temp_c=16.0,
            schedule_entity_id="schedule.custom_wk",
            use_workday=True,
            flex_margin_c=2.4,
            guests_temp_c=20.2,
            preheat_rate_c_per_h=0.65,
            preheat_dead_time_min=45,
            weekly_schedule=weekly,
        ),
    }
    opts = cc.UserPlannerOptions(
        optimization_goal=cc.OptimizationGoal.KWH,
        solo_upper_deficit_c=0.9,
        summer_enter_72h_c=17.5,
        summer_exit_72h_c=12.5,
        summer_exit_wk_deficit_c=1.1,
        eeprom_min_interval_s=1200,
        eeprom_daily_cap=55,
        dhw_base_target_c=50.5,
        dhw_guest_target_c=58.0,
        legionella_cutoff_c=63.5,
        watchdog_fallback_t_sup_c=29,
        t_sup_min_c=25,
        t_sup_max_c=36,
        max_surface_temp_c=26.5,
        min_run_s=4500,
        min_off_s=1500,
        zone_profiles=profiles,
    )
    opts_dec = state_codec.decode_planner_options(
        json.loads(json.dumps(cc.to_jsonable(opts), allow_nan=False))
    )
    _assert_field_parity(opts, opts_dec)
    _assert_field_parity(
        profiles[cc.ZoneKey.WK], opts_dec.zone_profiles[cc.ZoneKey.WK], baseline=wk_base
    )


# ============================================================================
# 7. CoordinatorSnapshot, Version Parity, HouseConfig & Safety Invariants
# ============================================================================


def test_coordinator_snapshot_defaults_and_json_export() -> None:
    """Verifies `CoordinatorSnapshot` defaults, `current_slot`, and JSON export."""
    t0 = 1_764_288_000
    mode = cc.EffectiveModeSnapshot(
        configured_mode=cc.SystemMode.SLIM,
        effective_mode=cc.SystemMode.SLIM,
        cooling_active=False,
        manual_summer_lock=False,
        reason=cc.ReasonCode.EPEX_CHARGING,
    )
    minimal = bridge_snapshot.CoordinatorSnapshot(
        wk=_make_zone_snapshot("wk", t0),
        kt=_make_zone_snapshot("kantoor", t0),
        mode=mode,
    )
    assert minimal.active_control is False
    assert minimal.forecast_quality is None
    assert minimal.auto_calibrate_enabled is True
    assert minimal.comfort_value_ct_per_c2h == pytest.approx(25.0)
    assert minimal.day_plan is None
    assert minimal.dhw_active is False
    assert minimal.legionella_active is False
    assert minimal.zone_live_states == {}

    slot = cc.PlanSlot(
        ts_utc=t0,
        wp_active=True,
        t_sup_c=30,
        buffer_harvest_active=False,
        dhw_reserved=False,
        p_kaal_eur_kwh=0.05,
        predicted_cop_cv=4.2,
        predicted_t_air_c=19.6,
        predicted_t_floor_c=23.1,
        predicted_t_surface_c=22.1,
        predicted_t_buf_c=30.0,
        q_fh_wk_w=2400.0,
        e_th_wp_kwh=0.95,
        e_el_total_kwh=0.23,
        slot_cost_ct=1.5,
    )
    day_plan = cc.DayPlan(
        created_ts_utc=t0,
        mode=mode,
        param_epoch=1,
        hysteresis_kept_previous=False,
        candidates_evaluated=120,
        compute_time_ms=14.2,
        objective=cc.ObjectiveBreakdown(12.5, 15.0, 1.0, 0.5, 5.0, 9.0, 3.8),
        blocks=(cc.HeatingBlock(start_slot=0, end_slot=8, t_sup_c=30),),
        slots=(slot,),
    )
    assert day_plan.current_slot == slot
    assert replace(day_plan, slots=()).current_slot is None

    full = bridge_snapshot.CoordinatorSnapshot(
        wk=_make_zone_snapshot("wk", t0),
        kt=_make_zone_snapshot("kantoor", t0),
        mode=mode,
        day_plan=day_plan,
        zone_overrides={
            cc.ZoneKey.WK: cc.ManualTempOverride(cc.ZoneKey.WK, 21.5, t0, t0 + 3600)
        },
        heartbeat_utc=t0,
        status_summary_nl="Slim laden",
        dhw_active=True,
        zone_live_states={
            cc.ZoneKey.WK: cc.ZoneLiveState(
                zone_key=cc.ZoneKey.WK,
                t_air_c=19.4,
                sensor_stale=False,
                manifold_offline=False,
                valve_open=True,
            )
        },
    )
    assert full.active_override_zones == (cc.ZoneKey.WK,)
    json.dumps(cc.to_jsonable(full), allow_nan=False)

    with pytest.raises(FrozenInstanceError):
        minimal.active_control = True  # type: ignore[misc]


def test_version_parity_house_config_compat_and_safety_invariants(
    tmp_path: Path,
) -> None:
    """Verifies manifest/const/pyproject parity, house_config compat, & safety."""
    repo_root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (repo_root / "custom_components" / "betonbatterij" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    pyproject = tomllib.loads(
        (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert const.VERSION == manifest["version"] == pyproject["project"]["version"]
    assert manifest["requirements"] == []
    assert manifest["domain"] == const.DOMAIN
    assert const.RUNTIME_STORE_KEY == "betonbatterij.runtime_state"
    assert const.RUNTIME_STORE_VERSION == 2
    assert tuple(str(z) for z in cc.CANONICAL_ZONE_KEYS) == const.CANONICAL_ZONE_KEYS

    # Legacy house_config backward-compatibility & bounds validation.
    legacy_path = tmp_path / "legacy_house_config.json"
    legacy_path.write_text(
        json.dumps(
            {
                "entities": {"buf_top_temp": "sensor.custom_buf_top"},
                "room_sensors": {"werkkamer_1e": "sensor.custom_wk1e_temp"},
            }
        ),
        encoding="utf-8",
    )
    entities, rooms = house_config.load_house_config(legacy_path)
    assert entities.buf_top_temp == "sensor.custom_buf_top"
    assert entities.sonoff_dhw_heater_switch == "switch.sww_extern_element"
    assert entities.sonoff_dhw_power_w == "sensor.sww_extern_element_vermogen"
    assert entities.dhw_top_temp == "sensor.sww_boiler_boven_temperatuur"
    assert (
        entities.wp_heatpump_state_switch
        == "switch.panasonic_heat_pump_main_heatpump_state"
    )
    assert rooms["werkkamer_1e"].resolution_c == pytest.approx(0.1)

    for bad_payload in (
        {"entities": {"pv_forecast_peak_kwp": 0.0}},
        {"entities": {"pv_forecast_tilt_deg": 95.0}},
        {"room_sensors": {"wk": {"resolution_c": 0.0}}},
    ):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError, match=r"Expected .* got "):
            house_config.load_house_config(bad_file)

    # Direct 2-register Panasonic/HeishaMon contract invariants.
    entity_fields = {f.name for f in fields(house_config.HouseEntityConfig)}
    step_fields = {f.name for f in fields(cc.ActuatorStepPlan)}
    assert "wp_heatpump_state_switch" in entity_fields
    assert "wp_heatpump_cmd" in step_fields
    assert "wp_z1_mode_cmd" not in step_fields
    assert "wp_dhw_mode_cmd" not in step_fields
    assert all(not n.startswith("schedule_") for n in entity_fields)


def test_zone_and_cop_parameter_roundtrip_and_twin_protocol() -> None:
    """Verifies ZoneParameters/CopParameters serialization & ThermalTwinProtocol."""
    from custom_components.betonbatterij.domain.twin import engine, priors

    assert pytest.approx(0.1) == const.FLOW_RATE_MIN_L_MIN
    assert pytest.approx(25.0) == const.FLOW_RATE_MAX_L_MIN
    assert pytest.approx(10_800.0) == const.MAX_RESTART_BRIDGE_GAP_S

    p_dict = priors.DAY1_PRIORS_WK.to_dict()
    assert contracts.ZoneParameters.from_dict(p_dict) == priors.DAY1_PRIORS_WK
    corrupt: dict[str, Any] = {
        **p_dict,
        "h_loss_w_k": float("nan"),
        "a_sol_m2": "not-a-number",
        "c_floor_wh_k": True,
    }
    assert (
        contracts.ZoneParameters.from_dict(corrupt, defaults=priors.DAY1_PRIORS_WK)
        == priors.DAY1_PRIORS_WK
    )
    with pytest.raises(ValueError, match="Missing or non-finite ZoneParameters field"):
        contracts.ZoneParameters.from_dict({"h_loss_w_k": 50.0})

    c_dict = priors.DAY1_COP_PARAMS.to_dict()
    assert contracts.CopParameters.from_dict(c_dict) == priors.DAY1_COP_PARAMS
    assert (
        contracts.CopParameters.from_dict({"eta_carnot_cv": float("inf")})
        == priors.DAY1_COP_PARAMS
    )

    eng = engine.DigitalTwinEngine()
    assert isinstance(eng, contracts.ThermalTwinProtocol)
    assert eng.get_zone_snapshot("wk").warmup_remaining_min == 0
