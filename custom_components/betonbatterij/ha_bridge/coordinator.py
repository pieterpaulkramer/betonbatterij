"""Multi-rate Home Assistant coordinator for BetonBatterij (Layer 1 + Layer 2a).

Thin `DataUpdateCoordinator[CoordinatorSnapshot]` orchestrator delegating pure
domain logic to `domain/` and HA I/O to `ha_bridge/*`. Lock hierarchy:
`_calibration_lock` (R1) > `{_planner_lock, _execution_lock}` (R2) >
`_processing_lock` (R3, < 20 ms, zero I/O); leaf locks `_runtime_save_lock` and
`_layer1_save_lock` are never nested inside `_processing_lock`.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, EVENT_HOMEASSISTANT_STOP
from homeassistant.core import Context, Event, HomeAssistant, callback
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_change,
    async_track_utc_time_change,
)
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

from .. import const, house_config
from ..domain import (
    block_evaluator,
    contracts,
    dhw_planner,
    hp_execution_fsm,
    hybrid_office,
    kpi_tracker,
    mhi_ac_guard,
    mode_controller,
    planning_pipeline,
    priors,
    solar_weather,
    sonoff_guard,
    time_utils,
    zone_arbiter,
)
from ..domain import (
    engine as twin_engine,
)
from ..domain import (
    layer2_contracts as l2,
)
from . import (
    accumulator,
    actuators,
    clock,
    forecast_fetcher,
    ha_state_reader,
    maintenance,
    persistence,
    row_utils,
    status_formatting,
    storage_ring,
    watchdog,
)
from .snapshot import CoordinatorSnapshot

_LOGGER = logging.getLogger(__name__)
_format_calibration_activity_message = maintenance.format_calibration_activity_message
_PRESENCE_SYNC_SUPPRESS_S: float = 3.0
_PLAN_DEBOUNCE_DEFAULT_S: float = 2.0
_SONOFF_FALLBACK_POWER_W: float = 2800.0
_ACTIVE_COMFORT_SOURCES: frozenset[l2.SetpointSource] = frozenset(
    {
        l2.SetpointSource.SCHEDULE_ACTIVE,
        l2.SetpointSource.FIXED_COMFORT,
        l2.SetpointSource.GUESTS,
        l2.SetpointSource.OVERRIDE,
        l2.SetpointSource.BOOST,
        l2.SetpointSource.VACATION_PREHEAT,
    }
)
__all__ = ["BetonBatterijCoordinator", "_format_calibration_activity_message"]


def _load_local_house_config(
    config_path: Path,
) -> tuple[
    house_config.HouseEntityConfig, dict[str, house_config.RoomSensorConfig], bool
]:
    """Load local house entity overrides when `config_path` exists on disk."""
    if config_path.is_file():
        loaded_entities, loaded_room_sensors = house_config.load_house_config(
            config_path
        )
        return loaded_entities, loaded_room_sensors, True
    return house_config.HOUSE_ENTITIES, dict(house_config.ROOM_SENSORS), False


def _persisted_runtime_fingerprint(
    state: l2.RuntimePersistenceState,
) -> tuple[Any, ...]:
    forecast_cache = state.forecast_cache
    if forecast_cache is not None:
        forecast_signature: tuple[Any, ...] | None = (
            forecast_cache.epex_fetched_utc,
            forecast_cache.weather_fetched_utc,
            forecast_cache.solar_fetched_utc,
            forecast_cache.schedules_by_entity,
        )
    else:
        forecast_signature = None

    if state.dhw.dhw_hot_streak_s >= sonoff_guard.DHW_HOT_SKIP_HOLD_S:
        quantized_hot_streak_s = sonoff_guard.DHW_HOT_SKIP_HOLD_S
    else:
        quantized_hot_streak_s = 0

    if state.dhw.legionella_above_60c_s >= sonoff_guard.LEGIONELLA_HOLD_S:
        quantized_legionella_s = sonoff_guard.LEGIONELLA_HOLD_S
    else:
        quantized_legionella_s = 0

    dhw_fingerprint = replace(
        state.dhw,
        dhw_hot_streak_s=quantized_hot_streak_s,
        legionella_above_60c_s=quantized_legionella_s,
    )
    return (
        state.active_control,
        replace(state.mode, t_out_72h_ring=()),
        state.overrides,
        dhw_fingerprint,
        state.execution,
        forecast_signature,
    )


def _prune_expired_runtime(
    state: l2.RuntimePersistenceState, now_utc: int
) -> l2.RuntimePersistenceState:
    overrides = state.overrides
    mode_state = state.mode
    kept_overrides = tuple(
        zone_override
        for zone_override in overrides.zone_overrides
        if zone_override.expires_at_utc is None
        or zone_override.expires_at_utc > now_utc
    )
    if (
        overrides.mhi_override_until_utc is not None
        and now_utc >= overrides.mhi_override_until_utc
    ):
        mhi_override_until_utc: int | None = None
    else:
        mhi_override_until_utc = overrides.mhi_override_until_utc

    if (
        mode_state.guests_until_utc is not None
        and now_utc >= mode_state.guests_until_utc
    ):
        guests_active = False
        guests_until_utc: int | None = None
    else:
        guests_active = mode_state.guests_active
        guests_until_utc = mode_state.guests_until_utc

    if (
        kept_overrides == overrides.zone_overrides
        and mhi_override_until_utc == overrides.mhi_override_until_utc
        and guests_active == mode_state.guests_active
        and guests_until_utc == mode_state.guests_until_utc
    ):
        return state
    return replace(
        state,
        mode=replace(
            mode_state,
            guests_active=guests_active,
            guests_until_utc=guests_until_utc,
        ),
        overrides=replace(
            overrides,
            zone_overrides=kept_overrides,
            mhi_override_until_utc=mhi_override_until_utc,
        ),
    )


def _remaining_slots(
    *, active: bool, anchor_utc: int | None, min_s: int, now_utc: int
) -> int:
    if not active or anchor_utc is None:
        return 0
    elapsed_s = max(0, now_utc - anchor_utc)
    remaining_s = max(0, min_s - elapsed_s)
    return math.ceil(remaining_s / const.DT_PLAN_S)


class BetonBatterijCoordinator(DataUpdateCoordinator[CoordinatorSnapshot]):
    """Central multi-rate coordinator for BetonBatterij Layer 1 + Layer 2a."""

    config_entry: ConfigEntry
    last_horizon: l2.HorizonForecast | None = None
    last_day_plan: l2.DayPlan | None = None
    last_dhw_plan: l2.DhwPlan | None = None
    last_control_intent: l2.ControlIntent | None = None
    last_step_plan: l2.ActuatorStepPlan | None = None
    last_kpi_snapshot: l2.KpiSnapshot | None = None
    last_heartbeat_utc: int | None = None
    last_telemetry: l2.ExecutionTelemetry | None = None
    active_problem_codes: tuple[str, ...] = ()
    _last_plan: planning_pipeline.PlanningPipelineOutput | None = None
    _last_bundle: ha_state_reader.LiveTelemetryBundle | None = None
    _start_unsub: Callable[[], None] | None = None
    _stop_unsub: Callable[[], None] | None = None
    _presence_unsub: Callable[[], None] | None = None
    _drain_followup_unsub: Callable[[], None] | None = None
    _plan_debounce_unsub: Callable[[], None] | None = None
    _backfill_task: asyncio.Task[Any] | None = None
    _last_exec_mono: float | None = None
    _last_now_utc: int | None = None
    _prev_threeway_valve: str | None = None

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Initialize Layer 1 & Layer 2a stores, domain controllers, and locks."""
        super().__init__(
            hass,
            _LOGGER,
            name=const.DOMAIN,
            config_entry=entry,
            update_interval=None,
            always_update=False,
        )
        self.entry = entry
        self.hub_device_id: str | None = None
        options = getattr(entry, "options", None) or {}
        self.flow_rates_l_min = row_utils.extract_flow_rates_from_entry(entry)

        ha_config = getattr(hass, "config", None)
        raw_lat = time_utils.parse_finite_float(getattr(ha_config, "latitude", None))
        raw_lon = time_utils.parse_finite_float(getattr(ha_config, "longitude", None))
        raw_tz = getattr(ha_config, "time_zone", None)
        if isinstance(raw_tz, str) and raw_tz.strip():
            self.tz_name: str = raw_tz.strip()
        else:
            self.tz_name = priors.TIMEZONE_NAME
        latitude_deg = raw_lat if raw_lat not in (None, 0.0) else None
        longitude_deg = raw_lon if raw_lon not in (None, 0.0) else None
        self.engine = twin_engine.DigitalTwinEngine(
            flow_rates_l_min=self.flow_rates_l_min,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
        )

        self.ringbuffer = storage_ring.ColumnarRingBuffer()
        self.clock_guard = clock.ClockJumpGuard()
        self.persistence = persistence.BetonBatterijPersistence(hass, self.ringbuffer)
        self.ring_store = self.persistence.ring_store
        self.entities = house_config.HOUSE_ENTITIES
        self.room_sensors = dict(house_config.ROOM_SENSORS)
        self.accumulator = accumulator.HAWindowAccumulator(
            hass, self.entities, self.room_sensors
        )
        self.local_config_loaded = False
        self.has_persisted_auto_cal_pref = False
        self.auto_calibrate_enabled = True
        self.fit_sensor_generation = 0
        self.last_raw_row: dict[str, float | int] = {}

        self.runtime_store = persistence.RuntimeStateStore(hass)
        self.runtime_state: l2.RuntimePersistenceState = l2.RuntimePersistenceState(
            active_control=False
        )
        self.planner_options: l2.UserPlannerOptions = (
            l2.UserPlannerOptions.from_options(options)
        )
        self.forecast_fetcher = forecast_fetcher.ForecastFetcher(
            hass,
            self.entities,
            tz_name=self.tz_name,
            lat_deg=self.engine.latitude_deg,
            lon_deg=self.engine.longitude_deg,
        )
        self.actuator_adapter = actuators.ActuatorAdapter(hass, self.entities)
        self.watchdog_manager = watchdog.WatchdogManager(
            hass, self.entities, self.room_sensors
        )
        self.block_evaluator = block_evaluator.BlockEvaluator()
        self.zone_arbiter = zone_arbiter.ZoneArbiter()
        self.hybrid_office = hybrid_office.HybridOfficeController()
        self.execution_fsm = hp_execution_fsm.HpExecutionFSM(
            self.planner_options, tz_name=self.tz_name
        )
        self.mhi_guard = mhi_ac_guard.MhiAcGuard(tz_name=self.tz_name)
        self.last_live_zones: dict[l2.ZoneKey, l2.ZoneLiveState] = {}

        self._calibration_lock = asyncio.Lock()
        self._planner_lock = asyncio.Lock()
        self._execution_lock = asyncio.Lock()
        self._processing_lock = asyncio.Lock()
        self._runtime_save_lock = asyncio.Lock()
        self._layer1_save_lock = asyncio.Lock()
        self._layer1_save_seq = 0
        self._layer1_last_saved_seq = 0
        self._unsubs: list[Callable[[], None]] = []
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._own_sync_context_ids: deque[str] = deque(maxlen=16)
        self._presence_sync_suppress_until_mono = 0.0
        self._wk_cold_streak_s = 0
        self._planning_input_version = 0
        self._pending_clear_ac_override = False
        self._pending_plan_bypass_hysteresis = False
        self._is_setup_done = False
        self._is_shut_down = False
        self._last_persisted_rt_fp = _persisted_runtime_fingerprint(self.runtime_state)

    # --- Snapshot Publishing & Async Helpers ---

    def _resolve_effective_mode(
        self,
        *,
        mode_state: l2.ModeState | None = None,
        wp_cooling_active: bool | None = None,
    ) -> l2.EffectiveModeSnapshot:
        if wp_cooling_active is not None:
            cooling_active = bool(wp_cooling_active)
        else:
            cooling_active = bool(
                self.last_telemetry and self.last_telemetry.wp_cooling_active
            )
        return mode_controller.resolve_effective_mode(
            mode_state or self.runtime_state.mode,
            wp_cooling_active=cooling_active,
        )

    @callback
    def _build_snapshot(self) -> CoordinatorSnapshot:
        runtime = self.runtime_state
        effective_mode = self._resolve_effective_mode()
        last_plan = self._last_plan
        dhw_live = self._last_bundle.dhw_live if self._last_bundle is not None else None
        if self._last_now_utc is not None:
            reference_utc = self._last_now_utc
        else:
            reference_utc = int(dt_util.utcnow().timestamp())

        active_zone_overrides: dict[l2.ZoneKey, l2.ZoneOverride] = {
            override.zone_key: override
            for override in runtime.overrides.zone_overrides
            if (
                override.expires_at_utc is None
                or override.expires_at_utc > reference_utc
            )
        }
        active_override_zones = tuple(
            zone_key
            for zone_key in l2.CANONICAL_ZONE_KEYS
            if zone_key in active_zone_overrides
        )
        dhw_active = bool(
            (
                runtime.active_control
                and self.execution_fsm.state is l2.ExecutionState.DHW_RUNNING
            )
            or (dhw_live is not None and dhw_live.threeway_valve == "Tank")
            or (
                self.last_telemetry is not None
                and self.last_telemetry.dhw.threeway_valve == "Tank"
            )
        )
        legionella_active = bool(
            (runtime.active_control and runtime.dhw.legionella_owned_by_bb)
            or (dhw_live is not None and dhw_live.sonoff_heater_on is True)
            or (
                self.last_telemetry is not None
                and self.last_telemetry.dhw.sonoff_heater_on is True
            )
        )
        legionella_plan = last_plan.legionella_plan if last_plan is not None else None
        battery_charge = last_plan.battery_charge if last_plan is not None else None
        mhi_override_active = bool(
            runtime.overrides.mhi_override_until_utc is not None
            and runtime.overrides.mhi_override_until_utc > reference_utc
        )
        mhi_override_until_utc = (
            runtime.overrides.mhi_override_until_utc if mhi_override_active else None
        )
        forecast_quality = (
            self.last_horizon.quality if self.last_horizon is not None else None
        )
        status_summary_nl = status_formatting.format_hub_status_nl(
            effective_mode,
            self.last_day_plan,
            self.last_dhw_plan,
            legionella_plan,
            self.last_step_plan,
            active_control=runtime.active_control,
            tz_name=self.tz_name,
        )
        return CoordinatorSnapshot(
            wk=self.engine.get_zone_snapshot("wk"),
            kt=self.engine.get_zone_snapshot("kt"),
            mode=effective_mode,
            forecast_quality=forecast_quality,
            fit_sensor_generation=self.fit_sensor_generation,
            auto_calibrate_enabled=self.auto_calibrate_enabled,
            ringbuffer_rows=self.ringbuffer.row_count,
            active_control=runtime.active_control,
            comfort_value_ct_per_c2h=runtime.mode.comfort_value_ct_per_c2h,
            guests_active=runtime.mode.guests_active,
            guests_until_utc=runtime.mode.guests_until_utc,
            vacation_return_utc=runtime.mode.vacation_return_utc,
            day_plan=self.last_day_plan,
            battery_charge=battery_charge,
            dhw_plan=self.last_dhw_plan,
            legionella_plan=legionella_plan,
            control_intent=self.last_control_intent,
            step_plan=self.last_step_plan,
            kpi=self.last_kpi_snapshot,
            active_problem_codes=self.active_problem_codes,
            active_override_zones=active_override_zones,
            zone_overrides=MappingProxyType(active_zone_overrides),
            mhi_override_active=mhi_override_active,
            mhi_override_until_utc=mhi_override_until_utc,
            heartbeat_utc=self.last_heartbeat_utc,
            status_summary_nl=status_summary_nl,
            last_legionella_60c_utc=runtime.dhw.last_legionella_60c_utc,
            dhw_active=dhw_active,
            legionella_active=legionella_active,
            zone_live_states=MappingProxyType(dict(self.last_live_zones)),
        )

    def _notify_listeners(self) -> None:
        self.async_set_updated_data(self._build_snapshot())

    def _schedule_rt_save_if_dirty(self) -> None:
        runtime_fingerprint = _persisted_runtime_fingerprint(self.runtime_state)
        if runtime_fingerprint != self._last_persisted_rt_fp:
            self.runtime_store.schedule_save(self.runtime_state, delay_s=30.0)
            self._last_persisted_rt_fp = runtime_fingerprint

    async def _run_in_executor(self, func: Callable[..., Any], *args: Any) -> Any:
        executor_job_fn = getattr(self.hass, "async_add_executor_job", None)
        if callable(executor_job_fn):
            return await executor_job_fn(func, *args)
        return func(*args)

    def _spawn_background_task(self, coro: Any, name: str) -> asyncio.Task[Any] | None:
        if self._is_shut_down:
            coro.close()
            return None
        try:
            task: asyncio.Task[Any] = asyncio.create_task(coro, name=name)
        except RuntimeError:
            coro.close()
            return None
        self._background_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(done_task)
            if not done_task.cancelled():
                task_exc = done_task.exception()
                if task_exc is not None:
                    _LOGGER.warning("Background task '%s' failed: %s", name, task_exc)

        task.add_done_callback(_on_done)
        return task

    def _schedule_timer(
        self, attr: str, delay_s: float, on_fire: Callable[[], Any]
    ) -> None:
        previous_unsub = getattr(self, attr)
        if previous_unsub is not None:
            previous_unsub()
            setattr(self, attr, None)
        if not self._is_shut_down:

            @callback
            def _fire(_now: datetime) -> None:
                setattr(self, attr, None)
                if not self._is_shut_down:
                    on_fire()

            setattr(
                self,
                attr,
                async_call_later(self.hass, max(0.0, float(delay_s)), _fire),
            )

    def _schedule_debounced_plan_tick(
        self,
        *,
        delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S,
        bypass_hysteresis: bool = False,
    ) -> None:
        if bypass_hysteresis:
            self._pending_plan_bypass_hysteresis = True

        def _run() -> None:
            should_bypass = self._pending_plan_bypass_hysteresis
            self._pending_plan_bypass_hysteresis = False
            self._spawn_background_task(
                self.async_run_plan_tick(bypass_hysteresis=should_bypass),
                f"{const.DOMAIN}_debounced_plan_tick",
            )

        self._schedule_timer("_plan_debounce_unsub", delay_s, _run)

    def _read_bundle(
        self,
        now_utc: int,
        mono_now: float,
        *,
        run_watchdog_check: bool = True,
    ) -> tuple[watchdog.WatchdogCheckResult, ha_state_reader.LiveTelemetryBundle]:
        if run_watchdog_check or self.watchdog_manager.last_check is None:
            heated_zones = ha_state_reader.read_heated_zones(self.hass, self.entities)
            watchdog_result = self.watchdog_manager.check_1m(
                now_utc, mono_now, heated_zones=heated_zones
            )
        else:
            watchdog_result = self.watchdog_manager.last_check
        bundle = ha_state_reader.read_live_bundle(
            self.hass,
            self.entities,
            self.room_sensors,
            self.engine,
            now_utc=now_utc,
            mono_now=mono_now,
            watchdog_result=watchdog_result,
            override_state=self.runtime_state.overrides,
            last_raw_row=self.last_raw_row,
        )
        self._last_bundle = bundle
        self.last_telemetry = bundle.telemetry
        self.last_live_zones = bundle.live_zones
        return watchdog_result, bundle

    # --- Setup & Lifecycle ---

    async def async_setup(self) -> None:
        """Set up stores, timers, boot reconciliation, and initial snapshot."""
        await self._async_setup()
        self.async_set_updated_data(await self._async_update_data())

    async def _async_update_data(self) -> CoordinatorSnapshot:
        return self._build_snapshot()

    async def _async_load_local_config(self) -> None:
        ha_config = getattr(self.hass, "config", None)
        config_path_fn = getattr(ha_config, "path", None)
        if callable(config_path_fn):
            config_path = Path(config_path_fn(house_config.LOCAL_CONFIG_FILENAME))
            try:
                (
                    loaded_entities,
                    loaded_room_sensors,
                    loaded_ok,
                ) = await self._run_in_executor(_load_local_house_config, config_path)
                self.entities = loaded_entities
                self.room_sensors = loaded_room_sensors
                self.local_config_loaded = loaded_ok
                if self.local_config_loaded:
                    _LOGGER.info("Loaded local config from %s", config_path)
                else:
                    _LOGGER.warning(
                        "Local config %s not found; placeholder IDs active",
                        config_path,
                    )
            except (OSError, ValueError) as err:
                self.entities = house_config.HOUSE_ENTITIES
                self.room_sensors = dict(house_config.ROOM_SENSORS)
                self.local_config_loaded = False
                _LOGGER.warning(
                    "Failed loading local config %s (%s); using defaults",
                    config_path,
                    err,
                )

        self.accumulator.configure(self.entities, self.room_sensors)
        self.forecast_fetcher.entities = self.entities
        self.actuator_adapter.entities = self.entities
        self.watchdog_manager.entities = self.entities
        self.watchdog_manager.room_sensors = dict(self.room_sensors)
        if hasattr(self.engine, "update_pv_geometry"):
            self.engine.update_pv_geometry(
                self.entities.pv_forecast_peak_kwp,
                self.entities.pv_forecast_tilt_deg,
                self.entities.pv_forecast_azimuth_deg,
            )

    async def _async_restore_layer1_state(self) -> int:
        state_payload, episodes_payload, _ = await self.persistence.async_load_all()
        if isinstance(state_payload, Mapping):
            saved_ts_utc = int(state_payload.get("last_ts_utc", 0) or 0)
            engine_dict: dict[str, Any] = dict(state_payload.get("engine") or {})
        else:
            saved_ts_utc = 0
            engine_dict = {}
        if (
            isinstance(state_payload, Mapping)
            and "auto_calibrate_enabled" in state_payload
        ):
            self.auto_calibrate_enabled = bool(state_payload["auto_calibrate_enabled"])
            self.has_persisted_auto_cal_pref = True
        if (
            isinstance(episodes_payload, Mapping)
            and episodes_payload.get("episode_bank") is not None
        ):
            engine_dict["episode_bank"] = episodes_payload["episode_bank"]
        if engine_dict:
            try:
                self.engine.load_state_dict(engine_dict)
            except Exception as err:
                _LOGGER.warning(
                    "Failed restoring engine state; continuing with priors: %s", err
                )
        self.engine.update_flow_rates(self.flow_rates_l_min)
        return saved_ts_utc

    async def _async_restore_runtime_state(self, now_utc: int, t_mono: float) -> None:
        loaded_runtime = await self.runtime_store.async_load()
        self.runtime_state = loaded_runtime
        self._last_persisted_rt_fp = _persisted_runtime_fingerprint(loaded_runtime)
        self.last_kpi_snapshot = kpi_tracker.build_kpi_snapshot(
            loaded_runtime.kpi,
            is_heating_mode=loaded_runtime.mode.system_mode is l2.SystemMode.SLIM,
        )
        if getattr(self.hass, "states", None) is not None:
            _, boot_bundle = self._read_bundle(now_utc, t_mono)
            boot_telemetry: l2.ExecutionTelemetry | None = boot_bundle.telemetry
        else:
            boot_telemetry = None
        if boot_telemetry is not None:
            self._prev_threeway_valve = boot_telemetry.dhw.threeway_valve
        self.execution_fsm.restore_from_persistence(
            loaded_runtime.execution,
            now_utc,
            t_mono,
            live_telemetry=boot_telemetry,
        )
        if loaded_runtime.active_control and boot_telemetry is not None:
            self.runtime_state = replace(
                self.runtime_state,
                execution=self.execution_fsm.export_persistence(
                    utc_now=now_utc, mono_now=t_mono
                ),
            )
        self.mhi_guard.restore_override(
            loaded_runtime.overrides.mhi_override_until_utc,
            loaded_runtime.overrides.mhi_last_sent_cmd,
        )

    def _setup_ringbuffer_and_eval_tasks(self, now_utc: int, t_mono: float) -> None:
        create_bg_task = getattr(self.hass, "async_create_background_task", None)
        aligned_now_utc = (now_utc // const.DT_STEP_S) * const.DT_STEP_S
        if self.ringbuffer.row_count == 0:
            if callable(create_bg_task):
                self._backfill_task = create_bg_task(
                    maintenance.async_run_cold_start_maintenance(self),
                    f"{const.DOMAIN}_cold_start_backfill",
                )
            return

        gap_s = aligned_now_utc - self.ringbuffer.latest_ts_utc
        if (
            aligned_now_utc >= self.clock_guard.min_valid_utc
            and const.DT_STEP_S <= gap_s <= const.MAX_RESTART_BRIDGE_GAP_S
        ):
            bridged_window = self.accumulator.close_window(
                ts_utc=aligned_now_utc, t_mono=t_mono, window_dt=float(gap_s)
            )
            self._apply_closed_window(bridged_window, float(gap_s), bridged=True)
            self.clock_guard.record_bridged_utc(aligned_now_utc, t_mono)
        elif not self.last_raw_row:
            tail_columns = self.ringbuffer.get_columns(max_rows=1)
            if tail_columns.get("ts_utc"):
                self.last_raw_row = {
                    col_name: col_values[-1]
                    for col_name, col_values in tail_columns.items()
                    if col_values
                }
        if (
            self.engine.eval_report_wk is not None
            and self.engine.eval_report_kt is not None
        ):
            self.fit_sensor_generation += 1
        elif callable(create_bg_task):
            eval_task = create_bg_task(
                maintenance.async_refresh_14d_eval(self, flush=False),
                f"{const.DOMAIN}_initial_eval_refresh",
            )
            if isinstance(eval_task, asyncio.Task):
                self._background_tasks.add(eval_task)
                eval_task.add_done_callback(self._background_tasks.discard)

    def _is_ha_running(self) -> bool:
        """Return True once HA startup has finished (defaults True for stubs)."""
        return bool(getattr(self.hass, "is_running", True))

    @callback
    def _on_ha_started(self, _event: Event) -> None:
        self._start_unsub = None
        if not self._is_shut_down:
            _LOGGER.debug("Home Assistant started; scheduling initial planning tick")
            self._schedule_debounced_plan_tick(delay_s=5.0, bypass_hysteresis=True)

    def _register_listeners_and_timers(self) -> None:
        self._unsubs.extend(
            (
                async_track_utc_time_change(
                    self.hass, self._async_on_1m_tick, second=0
                ),
                async_track_utc_time_change(
                    self.hass, self._async_on_5m_tick, minute=range(0, 60, 5), second=0
                ),
                async_track_utc_time_change(
                    self.hass, self._async_on_15m_tick, minute=(0, 15, 30, 45), second=0
                ),
                async_track_time_change(
                    self.hass,
                    self._async_on_6h_maintenance,
                    hour=[0, 6, 12, 18],
                    minute=15,
                    second=0,
                ),
                async_track_time_change(
                    self.hass,
                    self._async_on_weekly_calibration_slot,
                    hour=3,
                    minute=15,
                    second=0,
                ),
            )
        )
        if self.entities.presence_boolean:
            self._presence_unsub = async_track_state_change_event(
                self.hass,
                [self.entities.presence_boolean],
                self._async_on_presence_change,
            )
        event_bus = getattr(self.hass, "bus", None)
        if event_bus is not None and hasattr(event_bus, "async_listen_once"):
            self._stop_unsub = event_bus.async_listen_once(
                EVENT_HOMEASSISTANT_STOP, self._async_on_ha_stop
            )
        if (
            self.last_control_intent is None
            and not self._is_shut_down
            and getattr(self.hass, "states", None) is not None
        ):
            if (
                not self._is_ha_running()
                and event_bus is not None
                and hasattr(event_bus, "async_listen_once")
            ):
                _LOGGER.debug(
                    "Deferring initial planning until Home Assistant has started"
                )
                self._start_unsub = event_bus.async_listen_once(
                    EVENT_HOMEASSISTANT_STARTED, self._on_ha_started
                )
            else:
                self._schedule_debounced_plan_tick(delay_s=2.0, bypass_hysteresis=True)

    async def _async_setup(self) -> None:
        if self._is_setup_done:
            return
        self._is_setup_done = True

        await self._run_in_executor(time_utils.get_zoneinfo, self.tz_name)
        await self._async_load_local_config()
        saved_ts_utc = await self._async_restore_layer1_state()

        t_mono = time.monotonic()
        now_utc = int(dt_util.utcnow().timestamp())
        self._last_now_utc = now_utc
        self.clock_guard = clock.ClockJumpGuard(
            saved_wall_utc=max(saved_ts_utc, self.ringbuffer.latest_ts_utc),
            t_mono_start=t_mono,
        )
        self.accumulator.start()

        await self._async_restore_runtime_state(now_utc, t_mono)
        self._setup_ringbuffer_and_eval_tasks(now_utc, t_mono)
        self._register_listeners_and_timers()

    # --- Timescale 1: 1m Execution Tick (_execution_lock -> _processing_lock) ---

    def _build_startup_hold_intent(
        self,
        now_utc: int,
        mode: l2.EffectiveModeSnapshot,
        live_telemetry: l2.ExecutionTelemetry,
    ) -> l2.ControlIntent:
        is_summer_or_cooling = (
            mode.effective_mode is l2.SystemMode.ZOMER or mode.cooling_active
        )
        fsm_state = self.execution_fsm.state
        dhw_active = (not mode.cooling_active) and (
            live_telemetry.dhw.threeway_valve == "Tank"
            or fsm_state is l2.ExecutionState.DHW_RUNNING
        )
        cv_active = (
            (not is_summer_or_cooling)
            and (not dhw_active)
            and (
                fsm_state
                in (
                    l2.ExecutionState.CV_RUNNING,
                    l2.ExecutionState.START_KICK,
                    l2.ExecutionState.VALVE_PREOPEN,
                )
                or (
                    fsm_state is l2.ExecutionState.DEFROST_HOLD
                    and self.runtime_state.execution.wp_currently_running
                )
            )
        )
        if live_telemetry.wp_z1_target_temp_c is not None:
            fallback_target_c: float | int = live_telemetry.wp_z1_target_temp_c
        elif self.runtime_state.execution.last_z1_target_c is not None:
            fallback_target_c = self.runtime_state.execution.last_z1_target_c
        else:
            fallback_target_c = self.planner_options.watchdog_fallback_t_sup_c

        if cv_active:
            supply_target_c: int | None = max(
                self.planner_options.t_sup_min_c,
                min(self.planner_options.t_sup_max_c, int(fallback_target_c)),
            )
        else:
            supply_target_c = None

        zones: dict[l2.ZoneKey, l2.ZoneIntent] = {}
        for zone_key in l2.CANONICAL_ZONE_KEYS:
            is_valve_open_online = (
                cv_active
                and live_telemetry.valve_open_by_zone.get(zone_key) is True
                and zone_key.manifold_node_id not in live_telemetry.offline_manifolds
            )
            if is_valve_open_online:
                if zone_key is l2.ZoneKey.WK:
                    valve_kind = l2.ValveIntentKind.PRIMARY_DEMAND
                    zone_reason = l2.ReasonCode.PRIMARY_DEMAND
                else:
                    valve_kind = l2.ValveIntentKind.PIGGYBACK
                    zone_reason = l2.ReasonCode.UPPER_PIGGYBACK
                zones[zone_key] = l2.ZoneIntent(
                    zone_key=zone_key,
                    kind=valve_kind,
                    valve_open=True,
                    t_set_display_c=None,
                    t_set_internal_c=None,
                    reason=zone_reason,
                )
            else:
                if is_summer_or_cooling:
                    off_reason = mode.reason
                else:
                    off_reason = l2.ReasonCode.ON_TARGET
                zones[zone_key] = l2.ZoneIntent(
                    zone_key=zone_key,
                    kind=l2.ValveIntentKind.OFF,
                    valve_open=False,
                    t_set_display_c=None,
                    t_set_internal_c=None,
                    reason=off_reason,
                )

        legionella_requested = (not mode.cooling_active) and bool(
            self.runtime_state.dhw.legionella_owned_by_bb
            and live_telemetry.dhw.sonoff_heater_on is True
        )
        return l2.ControlIntent(
            generated_utc=now_utc,
            mode=mode,
            cv_run_requested=cv_active,
            t_sup_target_c=supply_target_c,
            dhw_run_requested=dhw_active,
            dhw_force_pulse=False,
            dhw_target_temp_c=None,
            legionella_heater_requested=legionella_requested,
            buffer_harvesting_allowed=not is_summer_or_cooling,
            summer_exercise_requested=False,
            zone_intents=zones,
            office_ac_intent=l2.OfficeAcIntent(
                l2.OfficeMode.OFF, "off", None, "quiet", send_command=False
            ),
        )

    def _patch_1m_intent(
        self,
        base: l2.ControlIntent,
        effective_mode: l2.EffectiveModeSnapshot,
        watchdog_result: watchdog.WatchdogCheckResult,
        pending_dhw_target_c: float | None,
        *,
        clear_ac_now: bool,
        live_ac_mode: str | None = None,
    ) -> l2.ControlIntent:
        is_summer_or_cooling = (
            effective_mode.effective_mode is l2.SystemMode.ZOMER
            or effective_mode.cooling_active
        )
        zones = dict(base.zone_intents)
        for zone_key in l2.CANONICAL_ZONE_KEYS:
            existing_intent = zones.get(zone_key)
            if (
                zone_key in watchdog_result.stale_zones
                or zone_key in watchdog_result.unavailable_valve_zones
            ):
                if zone_key in watchdog_result.stale_zones:
                    lockout_reason = l2.ReasonCode.SENSOR_STALE
                else:
                    lockout_reason = l2.ReasonCode.MANIFOLD_OFFLINE
                if existing_intent is not None:
                    display_temp_c = existing_intent.t_set_display_c
                    override_active = existing_intent.override_active
                    override_until_utc = existing_intent.override_until_utc
                else:
                    display_temp_c = None
                    override_active = False
                    override_until_utc = None
                zones[zone_key] = l2.ZoneIntent(
                    zone_key=zone_key,
                    kind=l2.ValveIntentKind.STALE_LOCKOUT,
                    valve_open=False,
                    t_set_display_c=display_temp_c,
                    t_set_internal_c=None,
                    reason=lockout_reason,
                    override_active=override_active,
                    override_until_utc=override_until_utc,
                )
            elif (
                is_summer_or_cooling
                and existing_intent is not None
                and existing_intent.valve_open
            ):
                zones[zone_key] = l2.ZoneIntent(
                    zone_key=zone_key,
                    kind=l2.ValveIntentKind.OFF,
                    valve_open=False,
                    t_set_display_c=None,
                    t_set_internal_c=None,
                    reason=effective_mode.reason,
                )

        # Immediate 1m attic AC emergency stop on stale sensor or summer/cooling
        # stop, without disturbing user-initiated cooling ("cool"/"dry"/"fan_only").
        office_sensor_stale = l2.ZoneKey.KANTOOR in watchdog_result.stale_zones
        normalized_ac_mode = (
            live_ac_mode.strip().lower()
            if isinstance(live_ac_mode, str) and live_ac_mode.strip()
            else None
        )
        is_non_heating_ac_mode = normalized_ac_mode in ("cool", "dry", "fan_only")
        ac_heating_to_stop = normalized_ac_mode == "heat" or (
            not is_non_heating_ac_mode and base.office_ac_intent.hvac_mode == "heat"
        )
        force_clear_ac_override = False
        if office_sensor_stale:
            stop_stale_ac = not is_non_heating_ac_mode
            ac_intent = l2.OfficeAcIntent(
                l2.OfficeMode.OFF,
                "off",
                None,
                "quiet",
                request_floor_valve=False,
                send_command=stop_stale_ac,
                override_respected=False,
                reason=l2.ReasonCode.SENSOR_STALE,
            )
            force_clear_ac_override = stop_stale_ac
        elif is_summer_or_cooling:
            ac_intent = l2.OfficeAcIntent(
                l2.OfficeMode.OFF,
                "off",
                None,
                "quiet",
                request_floor_valve=False,
                send_command=ac_heating_to_stop,
                override_respected=False,
                reason=effective_mode.reason,
            )
            force_clear_ac_override = ac_heating_to_stop
        else:
            ac_intent = base.office_ac_intent

        if effective_mode.cooling_active:
            dhw_requested = False
            legionella_requested = False
        else:
            dhw_requested = base.dhw_run_requested
            legionella_requested = base.legionella_heater_requested

        cv_requested = (
            (not is_summer_or_cooling) and (not dhw_requested) and base.cv_run_requested
        )
        supply_target_c = base.t_sup_target_c if cv_requested else None
        dhw_force_pulse = base.dhw_force_pulse if dhw_requested else False
        dhw_target_write_c = (
            round(pending_dhw_target_c) if pending_dhw_target_c is not None else None
        )
        buffer_harvesting_allowed = (
            False if is_summer_or_cooling else base.buffer_harvesting_allowed
        )
        return l2.ControlIntent(
            base.generated_utc,
            effective_mode,
            cv_requested,
            supply_target_c,
            dhw_requested,
            dhw_force_pulse,
            dhw_target_write_c,
            legionella_requested,
            buffer_harvesting_allowed,
            base.summer_exercise_requested,
            zones,
            ac_intent,
            clear_ac_override=(clear_ac_now or force_clear_ac_override),
        )

    def _read_live_epex_eur_kwh(self, now_utc: int) -> float | None:
        if (
            self.last_horizon is not None
            and self.last_horizon.has_live_epex_prices
            and self.last_horizon.slots
        ):
            current_quarter_utc = (int(now_utc) // const.DT_PLAN_S) * const.DT_PLAN_S
            for slot in self.last_horizon.slots:
                if slot.ts_utc == current_quarter_utc:
                    return float(slot.p_kaal_eur_kwh)
            first_slot = self.last_horizon.slots[0]
            if first_slot.ts_utc <= now_utc < first_slot.ts_utc + const.DT_PLAN_S:
                return float(first_slot.p_kaal_eur_kwh)
        live_price = ha_state_reader.read_float_state(
            self.hass, self.entities.epex_price_eur_kwh
        )
        if live_price is not None:
            return live_price
        return time_utils.parse_finite_float(self.last_raw_row.get("epex_eur_kwh"))

    def _step_kpi(
        self,
        now_utc: int,
        dt_s: int,
        bundle: ha_state_reader.LiveTelemetryBundle,
        *,
        is_heating_mode: bool,
    ) -> tuple[l2.KpiState, l2.KpiSnapshot]:
        dhw_telemetry = bundle.telemetry.dhw
        wp_power_el_w = kpi_tracker.compute_wp_electrical_power_w(
            getattr(self.engine, "cop_params", priors.DAY1_COP_PARAMS),
            float(bundle.wp_power_raw_w or 0.0),
            float(bundle.telemetry.wp_compressor_freq_hz or 0.0),
            internal_heater_on=dhw_telemetry.wp_internal_heater_on,
        )
        if dhw_telemetry.sonoff_power_w is not None:
            sonoff_power_w = float(dhw_telemetry.sonoff_power_w)
        elif dhw_telemetry.sonoff_heater_on is True:
            sonoff_power_w = _SONOFF_FALLBACK_POWER_W
        else:
            sonoff_power_w = 0.0

        in_band: dict[l2.ZoneKey, bool] = {}
        if is_heating_mode and self._last_plan is not None:
            has_zone_snapshot = hasattr(self.engine, "get_zone_snapshot")
            living_room_open_window = bool(
                has_zone_snapshot
                and self.engine.get_zone_snapshot("wk").open_window_active
            )
            office_open_window = bool(
                has_zone_snapshot
                and self.engine.get_zone_snapshot("kt").open_window_active
            )
            for zone_key, zone_demand in self._last_plan.zone_demands.items():
                if not (
                    isinstance(zone_demand, l2.ActiveTarget)
                    and zone_demand.source in _ACTIVE_COMFORT_SOURCES
                ):
                    continue
                if (zone_key is l2.ZoneKey.WK and living_room_open_window) or (
                    zone_key is l2.ZoneKey.KANTOOR and office_open_window
                ):
                    continue
                live_zone = bundle.live_zones.get(zone_key)
                if (
                    live_zone is not None
                    and not live_zone.sensor_stale
                    and time_utils.is_finite_float(live_zone.t_air_c)
                ):
                    lower_bound_c = (
                        zone_demand.t_set_c - kpi_tracker.COMFORT_LOWER_TOL_C - 1e-9
                    )
                    upper_bound_c = (
                        zone_demand.t_set_c + kpi_tracker.COMFORT_UPPER_TOL_C + 1e-9
                    )
                    in_band[zone_key] = (
                        lower_bound_c <= live_zone.t_air_c <= upper_bound_c
                    )

        new_kpi = kpi_tracker.update_kpi_state(
            self.runtime_state.kpi,
            now_utc=now_utc,
            dt_s=float(dt_s),
            p_kaal_eur_kwh=self._read_live_epex_eur_kwh(now_utc),
            wp_power_el_w=wp_power_el_w,
            ac_power_el_w=float(bundle.ac_power_w or 0.0),
            sonoff_power_w=sonoff_power_w,
            wp_ops_counter=bundle.wp_ops_counter,
            active_zone_in_band=in_band,
            is_heating_mode=is_heating_mode,
            tz_name=self.tz_name,
        )
        return new_kpi, kpi_tracker.build_kpi_snapshot(
            new_kpi, is_heating_mode=is_heating_mode
        )

    def _apply_execution_rollback_unlocked(
        self,
        failed_steps: frozenset[str],
        *,
        utc_now: int,
        mono_now: float,
    ) -> None:
        self.execution_fsm.rollback_failed_steps(failed_steps)
        if "mhi_ac" in failed_steps:
            self.mhi_guard.rollback_failed_command()
        rolled_exec = self.execution_fsm.export_persistence(
            utc_now=utc_now, mono_now=mono_now
        )
        paused_mid_tick = not self.runtime_state.active_control
        if paused_mid_tick:
            rolled_exec = replace(
                rolled_exec,
                fsm_state=l2.ExecutionState.IDLE_OFF,
                wp_currently_running=False,
                run_started_utc=None,
                harvest_started_utc=None,
            )
            next_mhi_last_sent_cmd = None
        else:
            next_mhi_last_sent_cmd = self.mhi_guard.last_sent_cmd
        self.runtime_state = replace(
            self.runtime_state,
            execution=rolled_exec,
            overrides=replace(
                self.runtime_state.overrides,
                mhi_override_until_utc=self.mhi_guard.override_until_utc,
                mhi_last_sent_cmd=next_mhi_last_sent_cmd,
            ),
        )

    async def _async_on_1m_tick(self, now: datetime) -> None:
        if not self._is_ha_running():
            _LOGGER.debug("Skipping 1m execution tick while Home Assistant is starting")
            return
        await self.async_run_execution_tick(now_utc=int(now.timestamp()))

    async def async_run_execution_tick(
        self,
        *,
        now_utc: int | None = None,
        mono_now: float | None = None,
    ) -> l2.ActuatorStepPlan | None:
        """Execute one 3-phase 1-minute (or 5 s drain) execution cycle."""
        async with self._execution_lock:
            async with self._processing_lock:
                if self._is_shut_down:
                    return None
                if now_utc is not None:
                    utc_now = int(now_utc)
                else:
                    utc_now = int(dt_util.utcnow().timestamp())
                t_mono = float(mono_now) if mono_now is not None else time.monotonic()
                if self._last_exec_mono is None:
                    dt_exec_s = 60
                else:
                    dt_exec_s = max(0, min(600, round(t_mono - self._last_exec_mono)))
                self._last_exec_mono = t_mono
                self._last_now_utc = utc_now

                runtime = _prune_expired_runtime(self.runtime_state, utc_now)
                self.runtime_state = runtime
                watchdog_result, bundle = self._read_bundle(utc_now, t_mono)
                current_quarter_utc = (utc_now // const.DT_PLAN_S) * const.DT_PLAN_S
                updated_ring = mode_controller.update_t_out_72h_ring(
                    runtime.mode.t_out_72h_ring,
                    current_quarter_utc,
                    bundle.t_out_live_c,
                )
                if updated_ring != runtime.mode.t_out_72h_ring:
                    current_mode = replace(runtime.mode, t_out_72h_ring=updated_ring)
                else:
                    current_mode = runtime.mode

                wk_demand = (
                    self._last_plan.zone_demands.get(l2.ZoneKey.WK)
                    if self._last_plan is not None
                    else None
                )
                wk_profile = self.planner_options.zone_profiles.get(
                    l2.ZoneKey.WK, l2.default_zone_profiles()[l2.ZoneKey.WK]
                )
                if isinstance(wk_demand, l2.ActiveTarget):
                    t_set_wk_c = wk_demand.t_set_c
                else:
                    t_set_wk_c = wk_profile.comfort_temp_c

                mode_result = mode_controller.evaluate_mode_step(
                    current_mode,
                    self.planner_options,
                    wp_cooling_active=bundle.telemetry.wp_cooling_active,
                    t_air_wk_c=bundle.telemetry.t_air_by_zone.get(l2.ZoneKey.WK),
                    t_set_wk_c=t_set_wk_c,
                    now_utc=utc_now,
                    wk_cold_streak_s=self._wk_cold_streak_s,
                    dt_s=dt_exec_s,
                )
                self._wk_cold_streak_s = mode_result.wk_cold_streak_s
                mode_changed = (
                    mode_result.mode_state.system_mode is not current_mode.system_mode
                )
                current_mode = mode_result.mode_state
                effective_mode = self._resolve_effective_mode(
                    mode_state=current_mode,
                    wp_cooling_active=bundle.telemetry.wp_cooling_active,
                )
                prev_saved_dhw = runtime.dhw.saved_dhw_target_c
                guests_dhw = dhw_planner.resolve_guests_dhw_target(
                    bundle.dhw_live,
                    guests_active=current_mode.guests_active,
                    guests_until_utc=current_mode.guests_until_utc,
                    saved_dhw_target_c=prev_saved_dhw,
                    options=self.planner_options,
                    now_utc=utc_now,
                )
                dhw_telemetry = bundle.telemetry.dhw
                tank_just_completed = (
                    self._prev_threeway_valve == "Tank"
                    and dhw_telemetry.threeway_valve == "Room"
                )
                self._prev_threeway_valve = dhw_telemetry.threeway_valve
                is_heating_mode = effective_mode.effective_mode is l2.SystemMode.SLIM
                active_control_now = runtime.active_control

                if not active_control_now:
                    next_dhw = sonoff_guard.update_passive_dhw_streaks(
                        runtime.dhw,
                        wp_threeway_valve=dhw_telemetry.threeway_valve,
                        t_dhw_top_c=dhw_telemetry.t_top_c,
                        t_dhw_ntc_c=dhw_telemetry.t_ntc_c,
                        top_fresh=dhw_telemetry.top_fresh,
                        ntc_fresh=dhw_telemetry.ntc_fresh,
                        dhw_target_c=guests_dhw.effective_target_c,
                        now_utc=utc_now,
                        dt_s=float(dt_exec_s),
                        tank_just_completed=tank_just_completed,
                    )
                    next_execution = runtime.execution
                    next_overrides = runtime.overrides
                    step_plan: l2.ActuatorStepPlan | None = None
                    critical_save = mode_changed
                else:
                    if self.last_control_intent is not None:
                        base_intent = self.last_control_intent
                    else:
                        base_intent = self._build_startup_hold_intent(
                            utc_now, effective_mode, bundle.telemetry
                        )
                    clear_ac_now = (
                        self._pending_clear_ac_override or base_intent.clear_ac_override
                    )
                    self._pending_clear_ac_override = False
                    if (
                        self.last_control_intent is not None
                        and self.last_control_intent.clear_ac_override
                    ):
                        self.last_control_intent = replace(
                            self.last_control_intent, clear_ac_override=False
                        )
                    effective_intent = self._patch_1m_intent(
                        base_intent,
                        effective_mode,
                        watchdog_result,
                        guests_dhw.pending_target_write_c,
                        clear_ac_now=clear_ac_now,
                        live_ac_mode=bundle.telemetry.ac_hvac_mode,
                    )
                    raw_buffer_offsets = getattr(
                        self.engine, "buffer_offsets", priors.DAY1_BUFFER_OFFSETS
                    )
                    if isinstance(raw_buffer_offsets, contracts.BufferSensorOffsets):
                        buffer_offsets = raw_buffer_offsets
                    else:
                        buffer_offsets = priors.DAY1_BUFFER_OFFSETS
                    execution_result = planning_pipeline.step_domain_execution(
                        self.execution_fsm,
                        self.mhi_guard,
                        replace(
                            runtime.dhw,
                            saved_dhw_target_c=guests_dhw.saved_dhw_target_c,
                        ),
                        effective_intent,
                        bundle.telemetry,
                        self.planner_options,
                        utc_now,
                        t_mono,
                        buffer_offsets=buffer_offsets,
                        flow_rates_l_min=self.flow_rates_l_min,
                        dhw_target_c=guests_dhw.effective_target_c,
                        dt_s=float(dt_exec_s),
                        tank_just_completed=tank_just_completed,
                    )
                    step_plan = execution_result.step_plan
                    next_dhw = execution_result.dhw_runtime
                    next_execution = execution_result.execution_state
                    next_overrides = replace(
                        runtime.overrides,
                        mhi_override_until_utc=execution_result.mhi_override_until_utc,
                        mhi_last_sent_cmd=execution_result.mhi_last_sent_cmd,
                    )
                    saved_dhw_changed = (
                        execution_result.dhw_runtime.saved_dhw_target_c
                        != prev_saved_dhw
                    )
                    has_eeprom_write = step_plan.wp_force_dhw_cmd or any(
                        eeprom_cmd is not None
                        for eeprom_cmd in (
                            step_plan.wp_z1_mode_cmd,
                            step_plan.wp_z1_target_cmd,
                            step_plan.wp_operating_mode_cmd,
                            step_plan.wp_dhw_target_cmd,
                        )
                    )
                    critical_save = (
                        has_eeprom_write
                        or step_plan.sonoff_cmd is not None
                        or saved_dhw_changed
                        or mode_changed
                    )

                new_kpi, kpi_snapshot = self._step_kpi(
                    utc_now,
                    dt_exec_s,
                    bundle,
                    is_heating_mode=is_heating_mode,
                )
                self.runtime_state = replace(
                    runtime,
                    mode=current_mode,
                    overrides=next_overrides,
                    dhw=next_dhw,
                    execution=next_execution,
                    kpi=new_kpi,
                )
                self.last_step_plan = step_plan
                self.last_kpi_snapshot = kpi_snapshot
                self.last_heartbeat_utc = utc_now
                repair_signals = watchdog.RepairSignals(
                    monotonic_s=t_mono,
                    eeprom_writes_24h=(
                        step_plan.eeprom_writes_24h if step_plan is not None else 0
                    ),
                    eeprom_daily_cap=self.planner_options.eeprom_daily_cap,
                    wp_heating_mode=bundle.telemetry.wp_heating_mode,
                    wp_cooling_active=bundle.telemetry.wp_cooling_active,
                    forecast_quality=(
                        self.last_horizon.quality
                        if self.last_horizon is not None
                        else l2.ForecastQuality.FULL
                    ),
                    is_heating_season=is_heating_mode,
                    active_control=active_control_now,
                    is_summer=(effective_mode.effective_mode is l2.SystemMode.ZOMER),
                    suppress_forecast_outage=(
                        effective_mode.effective_mode is l2.SystemMode.ZOMER
                    ),
                )

            if active_control_now and step_plan is not None:
                failed_steps: frozenset[str] = await self.actuator_adapter.async_apply(
                    step_plan,
                    live_telemetry=bundle.telemetry,
                    active_control=True,
                )
            else:
                failed_steps = frozenset()

            if self._is_shut_down:
                if active_control_now and failed_steps:
                    async with self._processing_lock:
                        self._apply_execution_rollback_unlocked(
                            failed_steps, utc_now=utc_now, mono_now=t_mono
                        )
                return step_plan
            problem_codes = await self.watchdog_manager.async_reconcile_repairs(
                repair_signals
            )
            async with self._processing_lock:
                if active_control_now and failed_steps:
                    self._apply_execution_rollback_unlocked(
                        failed_steps, utc_now=utc_now, mono_now=t_mono
                    )
                if self._is_shut_down:
                    return step_plan
                self.active_problem_codes = problem_codes
                if not critical_save:
                    self._schedule_rt_save_if_dirty()
                if (
                    self.runtime_state.active_control
                    and active_control_now
                    and step_plan is not None
                    and step_plan.follow_up_delay_s
                    and step_plan.follow_up_delay_s > 0.0
                ):
                    self._schedule_timer(
                        "_drain_followup_unsub",
                        max(0.05, step_plan.follow_up_delay_s),
                        lambda: self._spawn_background_task(
                            self.async_run_execution_tick(),
                            f"{const.DOMAIN}_drain_followup_tick",
                        ),
                    )
                if mode_changed:
                    self._planning_input_version += 1
                    self._schedule_debounced_plan_tick(
                        delay_s=_PLAN_DEBOUNCE_DEFAULT_S, bypass_hysteresis=True
                    )
                self._notify_listeners()
            if critical_save and not self._is_shut_down:
                await self._async_persist_runtime_state_unlocked()
            return step_plan

    # --- Timescale 2: 5-Minute Layer 1 Digital Twin Tick ---

    def _apply_closed_window(
        self,
        closed: accumulator.WindowCloseResult,
        step_dt_s: float,
        *,
        bridged: bool = False,
    ) -> dict[str, float | int] | None:
        raw_row = closed.raw_row
        if bridged or (450.0 < step_dt_s <= const.MAX_RESTART_BRIDGE_GAP_S):
            raw_row["flags"] = int(raw_row["flags"]) | const.FLAG_GAP_BRIDGED
        floor_cooling_flag = bool(int(raw_row["flags"]) & const.FLAG_FLOOR_COOL)
        effective_mode = self._resolve_effective_mode(
            wp_cooling_active=floor_cooling_flag
        )
        if effective_mode.effective_mode is l2.SystemMode.ZOMER:
            raw_row["flags"] = int(raw_row["flags"]) | const.FLAG_SUMMER
        try:
            outputs = self.engine.process_5m_window(
                raw_row,
                temp_changed_wk=closed.temp_changed_wk,
                hum_changed_wk=closed.hum_changed_wk,
                stale_wk=closed.stale_wk,
                temp_changed_kt=closed.temp_changed_kt,
                hum_changed_kt=closed.hum_changed_kt,
                stale_kt=closed.stale_kt,
                dt_s=step_dt_s,
            )
        except Exception as err:
            if bridged:
                _LOGGER.warning(
                    "Failed bridging restart gap (%.0f s): %s", step_dt_s, err
                )
                return None
            raise
        row_utils.apply_engine_outputs_to_row(raw_row, outputs, engine=self.engine)
        self.ringbuffer.append_row(raw_row)
        self.last_raw_row = raw_row
        return raw_row

    async def _async_on_5m_tick(self, now: datetime) -> None:
        async with self._processing_lock:
            if self._is_shut_down:
                return
            t_mono = time.monotonic()
            aligned_utc = round(now.timestamp() / const.DT_STEP_S) * const.DT_STEP_S
            accepted, ts_utc, dt_mono = self.clock_guard.check_and_advance(
                aligned_utc, t_mono
            )
            if not accepted:
                self.accumulator.close_window(ts_utc=ts_utc, t_mono=t_mono)
                _LOGGER.warning(
                    "ClockJumpGuard skipped 5m tick (wall=%d, last=%d)",
                    ts_utc,
                    self.clock_guard.last_accepted_utc,
                )
                return
            closed_window = self.accumulator.close_window(ts_utc=ts_utc, t_mono=t_mono)
            prev_ts_utc = self.ringbuffer.latest_ts_utc
            if prev_ts_utc > 0 and ts_utc > prev_ts_utc:
                elapsed_utc_s = ts_utc - prev_ts_utc
                if elapsed_utc_s <= 330:
                    step_dt_s = float(const.DT_STEP_S)
                else:
                    step_dt_s = float(elapsed_utc_s)
            elif dt_mono <= 330.0:
                step_dt_s = float(const.DT_STEP_S)
            elif dt_mono <= const.MAX_RESTART_BRIDGE_GAP_S:
                step_dt_s = float(round(dt_mono))
            else:
                step_dt_s = dt_mono

            raw_row = self._apply_closed_window(closed_window, step_dt_s)
            if raw_row is not None:
                t_dak_c = time_utils.parse_finite_float(raw_row.get("t_out_dak_c"))
                t_weather_c = time_utils.parse_finite_float(
                    raw_row.get("t_out_weather_c")
                )
                t_hm_c = time_utils.parse_finite_float(raw_row.get("t_out_hm_c"))
                if t_dak_c is not None or t_weather_c is not None or t_hm_c is not None:
                    t_out_c = solar_weather.select_outdoor_temp(
                        ts_utc=ts_utc,
                        t_dak_c=t_dak_c,
                        t_weather_c=t_weather_c,
                        t_hm_ema_c=t_hm_c,
                        lat_deg=getattr(
                            self.engine, "latitude_deg", priors.LATITUDE_DEG
                        ),
                        lon_deg=getattr(
                            self.engine, "longitude_deg", priors.LONGITUDE_DEG
                        ),
                    )
                    current_quarter_utc = (ts_utc // const.DT_PLAN_S) * const.DT_PLAN_S
                    new_ring = mode_controller.update_t_out_72h_ring(
                        self.runtime_state.mode.t_out_72h_ring,
                        current_quarter_utc,
                        t_out_c,
                    )
                    if new_ring != self.runtime_state.mode.t_out_72h_ring:
                        self._set_mode(t_out_72h_ring=new_ring)
            self._notify_listeners()

    # --- Timescale 3: 15m Planning Tick (_planner_lock -> _processing_lock) ---

    async def _async_on_15m_tick(self, now: datetime) -> None:
        if not self._is_ha_running():
            _LOGGER.debug("Deferring 15m plan tick while Home Assistant is starting")
            return
        await self.async_run_plan_tick(now_utc=int(now.timestamp()))

    async def async_run_plan_tick(
        self,
        *,
        now_utc: int | None = None,
        bypass_hysteresis: bool = False,
        refresh_forecasts: bool = True,
    ) -> l2.ControlIntent | None:
        """Run one 3-phase 15-minute receding-horizon planning cycle."""
        async with self._planner_lock:
            async with self._processing_lock:
                if self._is_shut_down:
                    return None
                if now_utc is not None:
                    utc_now = int(now_utc)
                else:
                    utc_now = int(dt_util.utcnow().timestamp())
                t_mono = time.monotonic()
                self._last_now_utc = utc_now
                version_snap = self._planning_input_version
                if hasattr(self.engine, "capture_planning_snapshot"):
                    twin_snap: contracts.ThermalTwinProtocol = (
                        self.engine.capture_planning_snapshot()
                    )
                else:
                    twin_snap = self.engine
                captured_epoch = int(getattr(twin_snap, "param_epoch", 0))
                runtime_snapshot = _prune_expired_runtime(self.runtime_state, utc_now)
                self.runtime_state = runtime_snapshot
                options_snapshot = self.planner_options
                _, bundle = self._read_bundle(utc_now, t_mono, run_watchdog_check=False)

                raw_buffer_offsets = getattr(
                    self.engine, "buffer_offsets", priors.DAY1_BUFFER_OFFSETS
                )
                buf_top_offset_c = float(
                    getattr(raw_buffer_offsets, "buf_top_offset_c", 0.0)
                )
                if bundle.telemetry.t_buf_top_raw_c is not None:
                    t_buf_top_cal_c: float | None = (
                        bundle.telemetry.t_buf_top_raw_c + buf_top_offset_c
                    )
                else:
                    t_buf_top_cal_c = None

                if runtime_snapshot.active_control:
                    wp_cv_running_now = bool(
                        self.execution_fsm.state
                        in (l2.ExecutionState.START_KICK, l2.ExecutionState.CV_RUNNING)
                        or runtime_snapshot.execution.wp_currently_running
                    )
                    if bundle.telemetry.wp_z1_target_temp_c is not None:
                        active_cv_t_sup: int | None = (
                            bundle.telemetry.wp_z1_target_temp_c
                        )
                    else:
                        active_cv_t_sup = runtime_snapshot.execution.last_z1_target_c
                    remaining_min_run_slots = _remaining_slots(
                        active=wp_cv_running_now,
                        anchor_utc=runtime_snapshot.execution.run_started_utc,
                        min_s=options_snapshot.min_run_s,
                        now_utc=utc_now,
                    )
                    remaining_min_off_slots = _remaining_slots(
                        active=not wp_cv_running_now,
                        anchor_utc=runtime_snapshot.execution.run_stopped_utc,
                        min_s=options_snapshot.min_off_s,
                        now_utc=utc_now,
                    )
                else:
                    wp_cv_running_now = bool(
                        not bundle.telemetry.wp_cooling_active
                        and bundle.telemetry.dhw.threeway_valve != "Tank"
                        and time_utils.is_finite_float(
                            bundle.telemetry.wp_compressor_freq_hz
                        )
                        and float(bundle.telemetry.wp_compressor_freq_hz) >= 15.0
                    )
                    z1_target_c = bundle.telemetry.wp_z1_target_temp_c
                    if (
                        bundle.telemetry.wp_heating_mode == "direct"
                        and time_utils.is_finite_float(z1_target_c)
                        and options_snapshot.t_sup_min_c
                        <= z1_target_c
                        <= options_snapshot.t_sup_max_c
                    ):
                        active_cv_t_sup = int(z1_target_c)
                    elif wp_cv_running_now and time_utils.is_finite_float(
                        bundle.telemetry.wp_outlet_temp_c
                    ):
                        active_cv_t_sup = round(
                            float(bundle.telemetry.wp_outlet_temp_c)
                        )
                    else:
                        active_cv_t_sup = None
                    remaining_min_run_slots = 0
                    remaining_min_off_slots = 0

                default_profiles = l2.default_zone_profiles()
                unique_schedule_ids: set[str] = set()
                for zone_key in l2.CANONICAL_ZONE_KEYS:
                    zone_profile = options_snapshot.zone_profiles.get(
                        zone_key, default_profiles[zone_key]
                    )
                    if zone_profile.schedule_entity_id:
                        unique_schedule_ids.add(zone_profile.schedule_entity_id)
                schedule_entity_ids = tuple(sorted(unique_schedule_ids))

                previous_plan_output = self._last_plan
                existing_cache = runtime_snapshot.forecast_cache
                workday_today = self.forecast_fetcher.read_workday_today()
                previous_day_plan = self.last_day_plan
                previous_dhw_plan = self.last_dhw_plan
                lat_deg = self.forecast_fetcher.lat_deg
                lon_deg = self.forecast_fetcher.lon_deg

            if refresh_forecasts:
                refreshed_cache: (
                    l2.ForecastCacheSnapshot | None
                ) = await self.forecast_fetcher.async_refresh_cache(
                    existing_cache,
                    now_utc=utc_now,
                    schedule_entity_ids=schedule_entity_ids,
                    fetch_epex=(
                        options_snapshot.optimization_goal is l2.OptimizationGoal.EPEX
                    ),
                )
            else:
                refreshed_cache = existing_cache

            effective_bypass_hysteresis = bool(bypass_hysteresis) or (
                refresh_forecasts
                and self.forecast_fetcher.last_epex_newly_covered_tomorrow
            )
            if previous_plan_output is not None:
                was_solo_active = dict(previous_plan_output.solo_active_zones)
                previous_office_intent = previous_plan_output.office_intent
            else:
                was_solo_active = {}
                previous_office_intent = None

            pipeline_input = planning_pipeline.PlanningPipelineInput(
                now_utc=utc_now,
                twin=twin_snap,
                runtime=replace(runtime_snapshot, forecast_cache=refreshed_cache),
                options=options_snapshot,
                ha_workday_today=workday_today,
                live_zones=bundle.live_zones,
                dhw_live=bundle.dhw_live,
                t_out_live_c=bundle.t_out_live_c,
                t_buf_top_cal_c=t_buf_top_cal_c,
                wp_cooling_active=bundle.telemetry.wp_cooling_active,
                wp_cv_running_now=wp_cv_running_now,
                active_cv_t_sup_c=active_cv_t_sup,
                remaining_min_run_slots=remaining_min_run_slots,
                remaining_min_off_slots=remaining_min_off_slots,
                current_screen_small_pos=bundle.screen_small_pos,
                current_screen_large_pos=bundle.screen_large_pos,
                q_int_kt_now_w=bundle.q_int_kt_w,
                ac_defrosting=bundle.telemetry.ac_defrosting,
                was_solo_active=was_solo_active,
                prev_office_intent=previous_office_intent,
                previous_plan=previous_day_plan,
                previous_dhw_plan=previous_dhw_plan,
                bypass_hysteresis=effective_bypass_hysteresis,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                ac_available=bundle.telemetry.ac_hvac_mode is not None,
                tz_name=self.tz_name,
            )
            plan_output: planning_pipeline.PlanningPipelineOutput = (
                await self._run_in_executor(
                    functools.partial(
                        planning_pipeline.run_planning_pipeline,
                        pipeline_input,
                        self.block_evaluator,
                        arbiter=self.zone_arbiter,
                        office_controller=self.hybrid_office,
                    )
                )
            )
            async with self._processing_lock:
                if self._is_shut_down:
                    return None
                current_runtime = self.runtime_state
                if self._planning_input_version != version_snap:
                    # Concurrent UI edit invalidated this plan; keep fresh
                    # cache only and trigger a replan.
                    if refreshed_cache != current_runtime.forecast_cache:
                        self.runtime_state = replace(
                            current_runtime, forecast_cache=refreshed_cache
                        )
                        self._schedule_rt_save_if_dirty()
                    self._schedule_debounced_plan_tick(
                        delay_s=0.2, bypass_hysteresis=True
                    )
                    return None

                self._last_plan = plan_output
                self.last_horizon = plan_output.horizon
                self.last_day_plan = plan_output.day_plan
                self.last_dhw_plan = plan_output.dhw_plan
                self.last_control_intent = plan_output.control_intent
                if plan_output.office_intent.hvac_mode == "heat":
                    next_hybrid_fan_mode: l2.FanModeLiteral | None = (
                        plan_output.office_intent.fan_mode
                    )
                else:
                    next_hybrid_fan_mode = (
                        current_runtime.overrides.hybrid_last_fan_mode
                    )
                next_overrides = replace(
                    current_runtime.overrides,
                    hybrid_office_mode=plan_output.office_intent.mode,
                    hybrid_last_fan_mode=next_hybrid_fan_mode,
                )
                if (
                    current_runtime.active_control
                    and current_runtime.dhw.saved_dhw_target_c
                    == runtime_snapshot.dhw.saved_dhw_target_c
                ):
                    next_dhw = replace(
                        current_runtime.dhw,
                        saved_dhw_target_c=(
                            plan_output.guests_dhw_resolution.saved_dhw_target_c
                        ),
                    )
                else:
                    next_dhw = current_runtime.dhw
                self.runtime_state = replace(
                    current_runtime,
                    overrides=next_overrides,
                    dhw=next_dhw,
                    forecast_cache=refreshed_cache,
                )
                self._schedule_rt_save_if_dirty()
                if int(getattr(self.engine, "param_epoch", 0)) != captured_epoch:
                    self._schedule_debounced_plan_tick(
                        delay_s=0.5, bypass_hysteresis=True
                    )
                self._notify_listeners()
                return plan_output.control_intent

    # --- 2-Way Presence Sync & UI Mutators ---

    async def _async_on_presence_change(self, event: Event) -> None:
        if (
            self._is_shut_down
            or time.monotonic() < self._presence_sync_suppress_until_mono
        ):
            return
        event_context = getattr(event, "context", None)
        event_context_id = getattr(event_context, "id", None)
        if (
            event_context_id is not None
            and event_context_id in self._own_sync_context_ids
        ):
            return
        event_data = getattr(event, "data", None)
        if isinstance(event_data, Mapping):
            new_state = event_data.get("new_state")
        else:
            new_state = None
        if new_state is not None:
            new_state_str = str(getattr(new_state, "state", "")).strip().lower()
        else:
            new_state_str = ""
        if new_state_str not in ("on", "off"):
            return

        should_save = False
        async with self._processing_lock:
            if self._is_shut_down:
                return
            utc_now = int(dt_util.utcnow().timestamp())
            self._last_now_utc = utc_now
            current_mode = self.runtime_state.mode
            if (
                new_state_str == "off"
                and current_mode.system_mode is not l2.SystemMode.AFWEZIG
            ):
                updated_mode, _ = mode_controller.apply_manual_mode_selection(
                    current_mode, l2.SystemMode.AFWEZIG, utc_now
                )
                self.runtime_state = replace(self.runtime_state, mode=updated_mode)
                should_save = True
            elif (
                new_state_str == "on"
                and current_mode.system_mode is l2.SystemMode.AFWEZIG
            ):
                restored_mode = (
                    current_mode.previous_non_away_mode
                    if current_mode.previous_non_away_mode is not l2.SystemMode.AFWEZIG
                    else l2.SystemMode.SLIM
                )
                if self.last_telemetry is not None:
                    t_air_wk_c = self.last_telemetry.t_air_by_zone.get(l2.ZoneKey.WK)
                else:
                    t_air_wk_c = None
                mode_result = mode_controller.evaluate_mode_step(
                    replace(
                        current_mode,
                        system_mode=restored_mode,
                        away_started_utc=None,
                        vacation_return_utc=None,
                    ),
                    self.planner_options,
                    wp_cooling_active=bool(
                        self.last_telemetry and self.last_telemetry.wp_cooling_active
                    ),
                    t_air_wk_c=t_air_wk_c,
                    t_set_wk_c=None,
                    now_utc=utc_now,
                    dt_s=0,
                )
                self.runtime_state = replace(
                    self.runtime_state, mode=mode_result.mode_state
                )
                should_save = True
            if should_save:
                self._mark_ui_changed()
        if should_save and not self._is_shut_down:
            await self._async_persist_runtime_state_unlocked()

    async def _async_sync_presence_entity(self, *, present: bool) -> None:
        entity_id = self.entities.presence_boolean
        services = getattr(self.hass, "services", None)
        if (
            not self.runtime_state.active_control
            or not entity_id
            or services is None
            or not hasattr(services, "async_call")
            or ha_state_reader.read_bool_state(self.hass, entity_id) is present
        ):
            return
        ha_context = Context()
        self._own_sync_context_ids.append(ha_context.id)
        self._presence_sync_suppress_until_mono = (
            time.monotonic() + _PRESENCE_SYNC_SUPPRESS_S
        )
        service_name = "turn_on" if present else "turn_off"
        try:
            await services.async_call(
                "input_boolean",
                service_name,
                {"entity_id": entity_id},
                blocking=False,
                context=ha_context,
            )
        except TypeError:
            await services.async_call(
                "input_boolean",
                service_name,
                {"entity_id": entity_id},
                blocking=False,
            )
        except Exception as err:
            _LOGGER.warning("Failed syncing %s -> %s: %s", entity_id, service_name, err)

    def _set_mode(self, **changes: Any) -> None:
        self.runtime_state = replace(
            self.runtime_state, mode=replace(self.runtime_state.mode, **changes)
        )

    def _mark_ui_changed(self, *, delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S) -> None:
        self._planning_input_version += 1
        self._schedule_debounced_plan_tick(delay_s=delay_s, bypass_hysteresis=True)
        self._notify_listeners()

    async def _async_ui_edit(
        self,
        mutator: Callable[[int], None],
        *,
        delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S,
        serialize_execution: bool = False,
    ) -> None:
        if serialize_execution:
            async with self._execution_lock, self._processing_lock:
                utc_now = int(dt_util.utcnow().timestamp())
                self._last_now_utc = utc_now
                mutator(utc_now)
                self._mark_ui_changed(delay_s=delay_s)
        else:
            async with self._processing_lock:
                utc_now = int(dt_util.utcnow().timestamp())
                self._last_now_utc = utc_now
                mutator(utc_now)
                self._mark_ui_changed(delay_s=delay_s)
        await self._async_persist_runtime_state_unlocked()

    def _set_zone_override_unlocked(
        self,
        zone_key: l2.ZoneKey,
        new_override: l2.ZoneOverride | None,
        *,
        clear_mhi: bool = False,
        clear_only_cls: type[l2.ZoneOverride] | None = None,
    ) -> None:
        current_overrides = self.runtime_state.overrides
        if new_override is None and clear_only_cls is not None:
            has_matching_override = any(
                override.zone_key is zone_key and isinstance(override, clear_only_cls)
                for override in current_overrides.zone_overrides
            )
            if not has_matching_override:
                return
        kept_overrides = tuple(
            override
            for override in current_overrides.zone_overrides
            if override.zone_key is not zone_key
        )
        if new_override is not None:
            kept_overrides = (*kept_overrides, new_override)
        mhi_override_until_utc = current_overrides.mhi_override_until_utc
        mhi_last_sent_cmd = current_overrides.mhi_last_sent_cmd
        if clear_mhi:
            self.mhi_guard.clear_override()
            self._pending_clear_ac_override = True
            mhi_override_until_utc = None
            mhi_last_sent_cmd = None
        self.runtime_state = replace(
            self.runtime_state,
            overrides=replace(
                current_overrides,
                zone_overrides=kept_overrides,
                mhi_override_until_utc=mhi_override_until_utc,
                mhi_last_sent_cmd=mhi_last_sent_cmd,
            ),
        )

    async def async_set_system_mode(self, mode: l2.SystemMode | str) -> None:
        """Switch top-level `SystemMode` (`slim`/`afwezig`/`zomer`)."""
        target_mode = l2.SystemMode(mode)
        sync_present: bool | None = None

        def _apply(utc_now: int) -> None:
            nonlocal sync_present
            was_away = self.runtime_state.mode.system_mode is l2.SystemMode.AFWEZIG
            updated_mode, _ = mode_controller.apply_manual_mode_selection(
                self.runtime_state.mode, target_mode, utc_now
            )
            self._wk_cold_streak_s = 0
            self.runtime_state = replace(self.runtime_state, mode=updated_mode)
            if self.runtime_state.active_control:
                if target_mode is l2.SystemMode.AFWEZIG:
                    sync_present = False
                elif was_away:
                    sync_present = True

        await self._async_ui_edit(_apply)
        if sync_present is not None:
            await self._async_sync_presence_entity(present=sync_present)

    async def async_set_comfort_value(self, ct_per_h: float) -> None:
        """Update comfort weighting slider `[5.0, 100.0] ct/(°C²·h)`."""
        if not time_utils.is_finite_float(ct_per_h):
            raise ValueError(f"Invalid comfort value: {ct_per_h!r}")
        clamped_ct_per_h = max(
            const.COMFORT_VALUE_MIN_CT_H,
            min(const.COMFORT_VALUE_MAX_CT_H, float(ct_per_h)),
        )

        def _apply_comfort_value(_utc_now: int) -> None:
            self._set_mode(comfort_value_ct_per_c2h=clamped_ct_per_h)

        await self._async_ui_edit(_apply_comfort_value)

    async def async_set_active_control(self, *, enabled: bool) -> None:
        """Toggle active hardware control; `False -> True` reconciles live FSM."""
        new_active = bool(enabled)
        async with self._execution_lock, self._processing_lock:
            was_active = self.runtime_state.active_control
            if was_active and not new_active:
                if self._drain_followup_unsub is not None:
                    self._drain_followup_unsub()
                    self._drain_followup_unsub = None
                self.last_step_plan = None
                self._pending_clear_ac_override = False
                clean_execution = replace(
                    self.runtime_state.execution,
                    fsm_state=l2.ExecutionState.IDLE_OFF,
                    wp_currently_running=False,
                    run_started_utc=None,
                    harvest_started_utc=None,
                )
                clean_overrides = replace(
                    self.runtime_state.overrides,
                    mhi_last_sent_cmd=None,
                )
                self.runtime_state = replace(
                    self.runtime_state,
                    active_control=False,
                    execution=clean_execution,
                    overrides=clean_overrides,
                )
                self._mark_ui_changed(delay_s=0.5)
            elif not was_active and new_active:
                self._pending_clear_ac_override = False
                self.runtime_state = replace(self.runtime_state, active_control=True)
                utc_now = int(dt_util.utcnow().timestamp())
                self._last_now_utc = utc_now
                t_mono = time.monotonic()
                if getattr(self.hass, "states", None) is not None:
                    _, live_bundle = self._read_bundle(utc_now, t_mono)
                    live_telemetry: l2.ExecutionTelemetry | None = live_bundle.telemetry
                else:
                    live_telemetry = self.last_telemetry
                self.execution_fsm.restore_from_persistence(
                    self.runtime_state.execution,
                    utc_now,
                    t_mono,
                    live_telemetry=live_telemetry,
                )
                self.runtime_state = replace(
                    self.runtime_state,
                    execution=self.execution_fsm.export_persistence(
                        utc_now=utc_now, mono_now=t_mono
                    ),
                )
                self.mhi_guard.restore_override(
                    self.runtime_state.overrides.mhi_override_until_utc,
                    self.runtime_state.overrides.mhi_last_sent_cmd,
                )
                self._mark_ui_changed(delay_s=0.5)
            else:
                self._notify_listeners()
        await self._async_persist_runtime_state_unlocked()

    async def async_set_guests(
        self, *, enabled: bool, until_utc: int | None = None
    ) -> None:
        """Toggle Guest mode; clear when `until_utc` is in the past."""

        def _apply_guests(utc_now: int) -> None:
            if not enabled:
                resolved_enabled = False
                resolved_until_utc: int | None = None
            elif until_utc is not None:
                if int(until_utc) > utc_now:
                    resolved_enabled = True
                    resolved_until_utc = int(until_utc)
                else:
                    resolved_enabled = False
                    resolved_until_utc = None
            else:
                existing_until = self.runtime_state.mode.guests_until_utc
                resolved_enabled = True
                resolved_until_utc = (
                    existing_until
                    if existing_until is not None and existing_until > utc_now
                    else None
                )
            self._set_mode(
                guests_active=resolved_enabled,
                guests_until_utc=resolved_until_utc,
            )

        await self._async_ui_edit(_apply_guests)

    async def async_set_vacation_return(self, return_utc: int | None) -> None:
        """Set a future vacation return timestamp, or clear it when `None`/past."""

        def _apply_vacation_return(utc_now: int) -> None:
            if return_utc is not None and int(return_utc) > utc_now:
                resolved_return_utc: int | None = int(return_utc)
            else:
                resolved_return_utc = None
            self._set_mode(vacation_return_utc=resolved_return_utc)

        await self._async_ui_edit(_apply_vacation_return)

    async def async_set_zone_override(
        self, zone_key: l2.ZoneKey | str, temp_c: float
    ) -> None:
        """Set manual temperature override until local 23:00 (clears MHI on kt)."""
        resolved_zone = l2.ZoneKey(zone_key)
        if not time_utils.is_finite_float(temp_c):
            raise ValueError(f"Invalid target temperature: {temp_c!r}")
        clamped_temp_c = max(15.0, min(24.0, float(temp_c)))
        clear_mhi = resolved_zone is l2.ZoneKey.KANTOOR

        def _apply_override(utc_now: int) -> None:
            expires_at_utc = l2.compute_next_2300_local_utc(
                utc_now, tz_name=self.tz_name
            )
            override = l2.ManualTempOverride(
                resolved_zone, clamped_temp_c, utc_now, expires_at_utc
            )
            self._set_zone_override_unlocked(
                resolved_zone,
                override,
                clear_mhi=clear_mhi,
            )

        await self._async_ui_edit(_apply_override, serialize_execution=clear_mhi)

    async def async_set_zone_preset(
        self, zone_key: l2.ZoneKey | str, preset: Literal["none", "boost"]
    ) -> None:
        """Toggle `'boost'` (*Nu warm*, until 23:00) or `'none'` for `zone_key`."""
        resolved_zone = l2.ZoneKey(zone_key)
        if preset not in ("none", "boost"):
            raise ValueError(f"Invalid preset mode: {preset!r}")
        clear_mhi = preset == "boost" and resolved_zone is l2.ZoneKey.KANTOOR

        def _apply_preset(utc_now: int) -> None:
            if preset == "boost":
                default_profiles = l2.default_zone_profiles()
                zone_profile = self.planner_options.zone_profiles.get(
                    resolved_zone, default_profiles[resolved_zone]
                )
                expires_at_utc = l2.compute_next_2300_local_utc(
                    utc_now, tz_name=self.tz_name
                )
                boost_override: l2.ZoneOverride | None = l2.BoostOverride(
                    resolved_zone,
                    float(zone_profile.comfort_temp_c),
                    utc_now,
                    expires_at_utc,
                )
            else:
                boost_override = None
            self._set_zone_override_unlocked(
                resolved_zone,
                boost_override,
                clear_mhi=clear_mhi,
                clear_only_cls=l2.BoostOverride,
            )

        await self._async_ui_edit(_apply_preset, serialize_execution=clear_mhi)

    async def async_set_zone_hvac_mode(
        self, zone_key: l2.ZoneKey | str, hvac_mode: Literal["heat", "off"]
    ) -> None:
        """Set a zone thermostat to `'heat'` or `'off'` (until local 23:00)."""
        resolved_zone = l2.ZoneKey(zone_key)
        if hvac_mode not in ("heat", "off"):
            raise ValueError(f"Invalid hvac_mode: {hvac_mode!r}")
        clear_mhi = hvac_mode == "off" and resolved_zone is l2.ZoneKey.KANTOOR

        def _apply_hvac_mode(utc_now: int) -> None:
            if hvac_mode == "off":
                expires_at_utc = l2.compute_next_2300_local_utc(
                    utc_now, tz_name=self.tz_name
                )
                off_override: l2.ZoneOverride | None = l2.ManualOffOverride(
                    resolved_zone, utc_now, expires_at_utc
                )
            else:
                off_override = None
            self._set_zone_override_unlocked(
                resolved_zone,
                off_override,
                clear_mhi=clear_mhi,
                clear_only_cls=l2.ManualOffOverride,
            )

        await self._async_ui_edit(_apply_hvac_mode, serialize_execution=clear_mhi)

    async def async_clear_all_overrides(self) -> None:
        """Clear all room overrides, boosts, and MHI AC override."""

        def _clear(_utc_now: int) -> None:
            self.mhi_guard.clear_override()
            self._pending_clear_ac_override = True
            self.runtime_state = replace(
                self.runtime_state,
                overrides=replace(
                    self.runtime_state.overrides,
                    zone_overrides=(),
                    mhi_override_until_utc=None,
                    mhi_last_sent_cmd=None,
                ),
            )

        await self._async_ui_edit(_clear, delay_s=0.5, serialize_execution=True)

    def _apply_flows_unlocked(self, flows: Mapping[str, float]) -> None:
        self.flow_rates_l_min = {
            group_key: float(
                flows.get(group_key, const.DEFAULT_FLOW_RATES_L_MIN[group_key])
            )
            for group_key in const.ALL_HYDRAULIC_GROUPS
        }
        self.engine.update_flow_rates(self.flow_rates_l_min)

    async def async_reload_options(self, options: Mapping[str, Any]) -> None:
        """Reload flows & `UserPlannerOptions` without touching UI runtime SSOT."""
        options_dict = dict(options) if isinstance(options, Mapping) else {}
        new_flow_rates = row_utils.extract_flow_rates_from_entry(
            SimpleNamespace(options=options_dict)
        )
        new_planner_options = l2.UserPlannerOptions.from_options(options_dict)
        async with self._processing_lock:
            self._apply_flows_unlocked(new_flow_rates)
            self.planner_options = new_planner_options
            self.execution_fsm.update_options(new_planner_options)
            self._mark_ui_changed()
        if not self._is_shut_down:
            await self._async_save_layer1_state_only()

    # --- Layer 1 Maintenance Delegation (`maintenance.py`) & Storage / Shutdown ---

    async def _async_refresh_14d_eval(self, *, flush: bool = False) -> None:
        await maintenance.async_refresh_14d_eval(self, flush=flush)

    async def _async_on_6h_maintenance(self, _now: datetime) -> None:
        await maintenance.async_refresh_14d_eval(self, flush=True)

    async def _async_on_weekly_calibration_slot(self, now: datetime) -> None:
        if dt_util.as_local(now).weekday() == 6 and self.auto_calibrate_enabled:
            effective_mode = self._resolve_effective_mode()
            if (
                effective_mode.effective_mode is l2.SystemMode.ZOMER
                or effective_mode.cooling_active
            ):
                inhibit_reason: str | None = "zomer_or_cooling"
            else:
                inhibit_reason = None
            await maintenance.async_run_calibration_job(
                self, mode="auto_weekly", inhibit_reason=inhibit_reason
            )

    async def async_set_auto_calibrate(
        self, *, enabled: bool, persist: bool = True
    ) -> None:
        """Toggle automatic weekly Sunday `03:15` MAP calibration."""
        async with self._processing_lock:
            self.auto_calibrate_enabled = bool(enabled)
            self.has_persisted_auto_cal_pref = True
            self._notify_listeners()
        if persist and not self._is_shut_down:
            await self._async_save_layer1_state_only()

    async def async_trigger_manual_calibration(self) -> dict[str, Any]:
        """Run manual MAP calibration in executor and refresh fit sensors."""
        return await maintenance.async_run_calibration_job(self, mode="manual")

    async def async_trigger_rollback(self) -> bool:
        """Restore previous parameter snapshot with unlocked 14d evaluation."""
        return await maintenance.async_run_rollback(self)

    async def async_trigger_reset(self) -> None:
        """Reset parameters to Day-1 priors with unlocked 14d evaluation."""
        await maintenance.async_run_reset(self)

    async def async_trigger_export_csv(
        self, export_dir: str = const.EXPORT_DIR_DEFAULT
    ) -> tuple[str, str]:
        """Export `telemetry_5m.csv` and `fit_report.json` off the event loop."""
        return await maintenance.async_run_csv_export(self, export_dir=export_dir)

    async def async_get_telemetry_snapshot(
        self,
        *,
        days: int | None = None,
        include_lts: bool = True,
        include_episode_bank: bool = True,
    ) -> dict[str, Any]:
        """Return a PII-free, compressed RingBuffer + engine snapshot off-loop."""
        return await maintenance.async_build_telemetry_snapshot(
            self,
            days=days,
            include_lts=include_lts,
            include_episode_bank=include_episode_bank,
        )

    async def async_update_flow_rates(
        self, flow_rates_l_min: Mapping[str, float]
    ) -> None:
        """Apply updated manifold rotameter flow rates."""
        async with self._processing_lock:
            self._apply_flows_unlocked(flow_rates_l_min)
            self._notify_listeners()
        if not self._is_shut_down:
            await self._async_save_layer1_state_only()

    async def _async_persist_runtime_state_unlocked(self) -> None:
        async with self._runtime_save_lock:
            runtime_snapshot = self.runtime_state
            runtime_fingerprint = _persisted_runtime_fingerprint(runtime_snapshot)
            await self.runtime_store.async_save(runtime_snapshot)
            self._last_persisted_rt_fp = runtime_fingerprint

    def _capture_layer1_snapshot_unlocked(
        self,
    ) -> tuple[int, int, bool, dict[str, Any], Any]:
        self._layer1_save_seq += 1
        last_ts_utc = max(
            self.clock_guard.last_accepted_utc, self.ringbuffer.latest_ts_utc
        )
        engine_state, episode_bank = persistence.capture_engine_snapshot(self.engine)
        return (
            self._layer1_save_seq,
            last_ts_utc,
            self.auto_calibrate_enabled,
            engine_state,
            episode_bank,
        )

    async def _async_save_layer1_state_only(self) -> None:
        async with self._processing_lock:
            seq, last_ts_utc, auto_cal, engine_state, episode_bank = (
                self._capture_layer1_snapshot_unlocked()
            )
        async with self._layer1_save_lock:
            if seq < self._layer1_last_saved_seq:
                return
            await self.persistence.async_save_snapshot(
                last_ts_utc=last_ts_utc,
                auto_calibrate_enabled=auto_cal,
                engine_state=engine_state,
                episode_bank=episode_bank,
            )
            self._layer1_last_saved_seq = seq

    async def _async_flush_layer1_storage(self) -> None:
        async with self._processing_lock:
            seq, last_ts_utc, auto_cal, engine_state, episode_bank = (
                self._capture_layer1_snapshot_unlocked()
            )
        async with self._layer1_save_lock:
            await self.ring_store.async_save_dirty()
            if seq < self._layer1_last_saved_seq:
                return
            await self.persistence.async_save_snapshot(
                last_ts_utc=last_ts_utc,
                auto_calibrate_enabled=auto_cal,
                engine_state=engine_state,
                episode_bank=episode_bank,
            )
            self._layer1_last_saved_seq = seq

    async def async_save_state_only(self) -> None:
        """Persist Layer 1 engine state, preferences, and episode bank."""
        await self._async_save_layer1_state_only()

    async def async_flush_storage(self) -> None:
        """Persist dirty weekly ringbuffer chunks, engine state, and episodes."""
        await self._async_flush_layer1_storage()

    async def _async_on_ha_stop(self, _event: Event) -> None:
        self._stop_unsub = None
        await self.async_shutdown()

    async def async_shutdown(self) -> None:
        """Cancel timers/tasks, drain in-flight execution, snapshot, then flush."""
        if self._is_shut_down:
            return
        self._is_shut_down = True
        self.accumulator.stop()
        while self._unsubs:
            self._unsubs.pop()()
        for attr in (
            "_start_unsub",
            "_stop_unsub",
            "_presence_unsub",
            "_drain_followup_unsub",
            "_plan_debounce_unsub",
        ):
            unsub = getattr(self, attr)
            if unsub is not None:
                setattr(self, attr, None)
                unsub()

        drain_task_name = f"{const.DOMAIN}_drain_followup_tick"
        tasks = [
            candidate_task
            for candidate_task in (self._backfill_task, *tuple(self._background_tasks))
            if candidate_task is not None and not candidate_task.done()
        ]
        for task in tasks:
            if task.get_name() != drain_task_name:
                task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as err:
                _LOGGER.warning(
                    "Background task '%s' failed during shutdown: %s",
                    task.get_name(),
                    err,
                )
        self._background_tasks.clear()

        # Drain any in-flight Phase 2->3 execution tick (including rollback)
        # before taking the final snapshot under `_processing_lock`.
        async with self._execution_lock, self._processing_lock:
            self._is_shut_down = True
            runtime_snapshot = self.runtime_state
            setup_done = self._is_setup_done

        async def _safe(
            coro: Awaitable[Any], label: str, *, debug: bool = False
        ) -> None:
            try:
                await coro
            except Exception as err:
                if debug:
                    _LOGGER.debug("%s: %s", label, err)
                else:
                    _LOGGER.warning("%s: %s", label, err)

        await _safe(
            self.async_flush_storage(), "Error flushing Layer 1 storage on shutdown"
        )
        async with self._runtime_save_lock:
            needs_runtime_save = self.runtime_store.is_dirty or (
                setup_done and self.runtime_store.latest_state != runtime_snapshot
            )
            if needs_runtime_save:
                runtime_flush_coro: Awaitable[Any] = self.runtime_store.async_save(
                    runtime_snapshot
                )
            else:
                runtime_flush_coro = self.runtime_store.async_flush()
            await _safe(
                runtime_flush_coro,
                "Error flushing Layer 2a runtime store on shutdown",
            )
        await _safe(
            self.watchdog_manager.async_clear_stale_repairs(),
            "Skipping repair cleanup on shutdown",
            debug=True,
        )
