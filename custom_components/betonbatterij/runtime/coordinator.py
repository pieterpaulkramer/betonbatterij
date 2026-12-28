"""Multi-rate Home Assistant coordinator for BetonBatterij.

Thin `DataUpdateCoordinator[CoordinatorSnapshot]` orchestrator owning lifecycle,
timers, UI mutators, presence sync, snapshot assembly, 1-minute execution,
15-minute planning, and locks while delegating pure domain control/execution
steps to `domain/control/` and twin maintenance to `maintenance.py`. Lock hierarchy:
`_calibration_lock` (R1) > `{_planner_lock, _execution_lock}` (R2); leaf locks
`_runtime_save_lock`, `_layer1_save_lock`, and `_export_lock` serialize disk
persistence and diagnostic file exports.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, EVENT_HOMEASSISTANT_STOP
from homeassistant.core import CALLBACK_TYPE, Context, Event, HomeAssistant, callback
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
    contracts,
    primitives,
    state_codec,
    time_utils,
)
from ..domain.control import (
    execution_pipeline,
    hp_executor,
    mhi_ac_guard,
    mode_controller,
    sonoff_guard,
)
from ..domain.control_contracts import (
    CANONICAL_ZONE_KEYS,
    ActiveTarget,
    ActuatorStepPlan,
    BoostOverride,
    ControlIntent,
    DayPlan,
    DhwPlan,
    DhwRuntimeState,
    EffectiveModeSnapshot,
    ExecutionPersistenceState,
    ExecutionTelemetry,
    FanModeLiteral,
    ForecastCacheSnapshot,
    ForecastQuality,
    HorizonForecast,
    KpiSnapshot,
    KpiState,
    ManualOffOverride,
    ManualTempOverride,
    ModeState,
    OptimizationGoal,
    OverrideState,
    PrimaryActivity,
    RuntimePersistenceState,
    SystemMode,
    UserPlannerOptions,
    ValveIntentKind,
    ZoneKey,
    ZoneLiveState,
    ZoneOverride,
    compute_next_2300_local_utc,
    default_zone_profiles,
)
from ..domain.physics import building, solar_weather
from ..domain.planner import (
    dhw_planner,
    kpi_tracker,
    planning_pipeline,
)
from ..domain.twin import cop_model
from ..domain.twin import engine as twin_engine
from ..telemetry import accumulator, accumulator_core, row_utils
from ..telemetry.telemetry_db import TelemetryStorageError
from . import (
    clock,
    forecast_fetcher,
    ha_actuator,
    ha_reader,
    maintenance,
    persistence,
    status_formatting,
    watchdog,
)
from .snapshot import CoordinatorSnapshot

_LOGGER = logging.getLogger(__name__)


def _extract_flow_rates_from_options(
    options: Mapping[str, object] | None,
) -> dict[str, float]:
    """Read and clamp the 10 manifold rotameter flow rates from an options mapping."""
    flows: dict[str, float] = {}
    opts = options or {}
    for group in const.ALL_HYDRAULIC_GROUPS:
        opt_key = const.FLOW_OPTION_KEYS[group]
        raw = opts.get(opt_key, const.DEFAULT_FLOW_RATES_L_MIN[group])
        val = primitives.parse_finite_float(raw)
        if val is None:
            flows[group] = const.DEFAULT_FLOW_RATES_L_MIN[group]
        else:
            flows[group] = max(
                const.FLOW_RATE_MIN_L_MIN, min(const.FLOW_RATE_MAX_L_MIN, val)
            )
    return flows


_PRESENCE_SYNC_SUPPRESS_S: float = 3.0
_PLAN_DEBOUNCE_DEFAULT_S: float = 2.0
_SHUTDOWN_TASK_TIMEOUT_S: float = 10.0
_SONOFF_FALLBACK_POWER_W: float = 2800.0

__all__ = ["BetonBatterijCoordinator"]


@dataclass(frozen=True, slots=True)
class _ControlStepOutcome:
    step_plan: ActuatorStepPlan | None
    dhw_runtime: DhwRuntimeState
    execution_state: ExecutionPersistenceState
    overrides: OverrideState
    critical_save: bool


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
    state: RuntimePersistenceState,
) -> tuple[Any, ...]:
    forecast_cache = state.forecast_cache
    forecast_signature: tuple[Any, ...] | None = (
        (
            forecast_cache.epex_fetched_utc,
            forecast_cache.price_forecast_fetched_utc,
            forecast_cache.price_forecast_rate_limit_reset_utc,
            forecast_cache.weather_fetched_utc,
            forecast_cache.solar_fetched_utc,
            forecast_cache.schedules_by_entity,
        )
        if forecast_cache is not None
        else None
    )
    # Quantize per-tick DHW streaks and strip t_out_72h_ring below so normal
    # 1-minute ticks do not dirty the fingerprint and wear the SD card.
    quantized_hot_streak_s = (
        primitives.DHW_HOT_SKIP_HOLD_S
        if state.dhw.dhw_hot_streak_s >= primitives.DHW_HOT_SKIP_HOLD_S
        else 0
    )
    quantized_legionella_s = (
        sonoff_guard.LEGIONELLA_HOLD_S
        if state.dhw.legionella_above_60c_s >= sonoff_guard.LEGIONELLA_HOLD_S
        else 0
    )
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


def _extract_jeroen_api_key(options: Mapping[str, Any]) -> str | None:
    """Return trimmed non-empty Jeroen.nl API key from config entry options."""
    raw_key = options.get(const.CONF_JEROEN_API_KEY)
    if isinstance(raw_key, str):
        trimmed = raw_key.strip()
        if trimmed:
            return trimmed
    return None


def _collect_schedule_entity_ids(options: UserPlannerOptions) -> tuple[str, ...]:
    default_profiles = default_zone_profiles()
    unique_ids: set[str] = set()
    for zone_key in CANONICAL_ZONE_KEYS:
        profile = options.zone_profiles.get(zone_key, default_profiles[zone_key])
        if profile.schedule_entity_id:
            unique_ids.add(profile.schedule_entity_id)
    return tuple(sorted(unique_ids))


class BetonBatterijCoordinator(DataUpdateCoordinator[CoordinatorSnapshot]):
    """Central multi-rate coordinator for BetonBatterij.

    Seven-lock hierarchy (strict acquisition order, no global processing lock):
    - R1 ``_calibration_lock``: Outermost batch lock serializing cold-start
      backfill, 3-phase MAP calibration, 14-day evaluation refresh, parameter
      rollback, and Day-1 reset (``maintenance.py``).
    - R2 ``_planner_lock``: Serializes 15-minute receding-horizon planning
      ticks. Independent of ``_execution_lock`` — never nested with it.
    - R2 ``_execution_lock``: Serializes 1-minute / 5 s drain ticks,
      ``async_set_active_control``, MHI-clearing overrides
      (``serialize_execution=True``), and shutdown drain. Stays held across
      ``ActuatorAdapter.async_apply`` (bounded by the 20 s budget) and
      failed-step rollback; non-conflicting UI edits skip it, and
      ``reconcile_repairs()`` / ``async_persist_runtime_state()`` run outside
      it so disk I/O never blocks execution.
    - Leaf ``_window_apply_lock``: Serializes 5-minute window application and
      SQLite row persistence against cold-start backfill finalization
      (``_calibration_lock`` > ``_window_apply_lock``).
    - Leaf ``_runtime_save_lock``: Serializes coalesced atomic writes to
      ``betonbatterij.runtime_state`` (always acquired outside
      ``_execution_lock``).
    - Leaf ``_layer1_save_lock``: Captures twin/episode snapshots and
      serializes writes to ``betonbatterij.state`` and
      ``betonbatterij.episode_bank``.
    - Leaf ``_export_lock``: Serializes diagnostic CSV/JSON exports to disk.
    """

    config_entry: ConfigEntry

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Initialize twin & control stores, domain controllers, and locks."""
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
        self.last_horizon: HorizonForecast | None = None
        self.last_day_plan: DayPlan | None = None
        self.last_dhw_plan: DhwPlan | None = None
        self.last_control_intent: ControlIntent | None = None
        self.last_step_plan: ActuatorStepPlan | None = None
        self.last_kpi_snapshot: KpiSnapshot | None = None
        self.last_heartbeat_utc: int | None = None
        self.last_telemetry: ExecutionTelemetry | None = None
        self.active_problem_codes: tuple[str, ...] = ()
        self._last_bundle: ha_reader.LiveTelemetryBundle | None = None
        self._backfill_task: asyncio.Task[Any] | None = None
        self._last_now_utc: int | None = None
        options = entry.options or {}
        self.flow_rates_l_min = _extract_flow_rates_from_options(options)

        ha_config = hass.config
        raw_lat = primitives.parse_finite_float(ha_config.latitude)
        raw_lon = primitives.parse_finite_float(ha_config.longitude)
        raw_tz = ha_config.time_zone
        self.tz_name: str = (
            raw_tz.strip()
            if isinstance(raw_tz, str) and raw_tz.strip()
            else building.TIMEZONE_NAME
        )
        self.engine = twin_engine.DigitalTwinEngine(
            flow_rates_l_min=self.flow_rates_l_min,
            latitude_deg=raw_lat if raw_lat not in (None, 0.0) else None,
            longitude_deg=raw_lon if raw_lon not in (None, 0.0) else None,
        )

        self.clock_guard = clock.ClockJumpGuard()
        self.persistence = persistence.BetonBatterijPersistence(hass)
        self.telemetry_store = self.persistence.telemetry_store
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
        self.runtime_state: RuntimePersistenceState = RuntimePersistenceState(
            active_control=False
        )
        self.planner_options: UserPlannerOptions = state_codec.decode_planner_options(
            options
        )
        self.forecast_fetcher = forecast_fetcher.ForecastFetcher(
            hass,
            self.entities,
            tz_name=self.tz_name,
            lat_deg=self.engine.latitude_deg,
            lon_deg=self.engine.longitude_deg,
            jeroen_api_key=_extract_jeroen_api_key(options),
        )
        self.actuator_adapter = ha_actuator.ActuatorAdapter(hass, self.entities)
        self.watchdog_manager = watchdog.WatchdogManager(
            hass, self.entities, self.room_sensors
        )
        self.hp_executor = hp_executor.HpExecutor(self.planner_options)
        self.mhi_guard = mhi_ac_guard.MhiAcGuard(tz_name=self.tz_name)
        self.last_live_zones: dict[ZoneKey, ZoneLiveState] = {}

        self._calibration_lock = asyncio.Lock()
        self._planner_lock = asyncio.Lock()
        self._execution_lock = asyncio.Lock()
        self._window_apply_lock = asyncio.Lock()
        self._runtime_save_lock = asyncio.Lock()
        self._layer1_save_lock = asyncio.Lock()
        self._export_lock = asyncio.Lock()
        self._unsubs: list[CALLBACK_TYPE] = []
        self._named_unsubs: dict[str, CALLBACK_TYPE] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._own_sync_context_ids: deque[str] = deque(maxlen=16)
        self._presence_sync_suppress_until_mono = 0.0
        self._is_setup_done: bool = False
        self._is_shut_down: bool = False
        self._layer1_restored: bool = False
        self._runtime_restored: bool = False
        self._shutdown_lock: asyncio.Lock = asyncio.Lock()
        self._shutdown_completed: bool = False
        self._last_persisted_rt_fp = _persisted_runtime_fingerprint(self.runtime_state)

        self._last_exec_mono: float | None = None
        self._prev_threeway_valve: str | None = None
        self._wk_cold_streak_s: int = 0
        self._pending_clear_ac_override: bool = False
        self._last_plan: planning_pipeline.PlanningPipelineOutput | None = None
        self._plan_input_version: int = 0
        self._jeroen_key_generation: int = 0
        self._pending_bypass_hysteresis: bool = False
        self._plan_tick_waiting_for_lock: bool = False
        self._lockout_replan_for_intent: ControlIntent | None = None
        self._needs_live_restore: bool = False

    # --- Package Interface (`maintenance.py`) ---

    @property
    def calibration_lock(self) -> asyncio.Lock:
        """Outermost lock serializing backfill, calibration, and 14d evaluation."""
        return self._calibration_lock

    @property
    def window_apply_lock(self) -> asyncio.Lock:
        """Leaf lock serializing 5m window commits against backfill finalization."""
        return self._window_apply_lock

    @property
    def export_lock(self) -> asyncio.Lock:
        """Leaf lock serializing diagnostic CSV/JSON file exports."""
        return self._export_lock

    def is_shut_down(self) -> bool:
        """Return True once shutdown has begun."""
        return self._is_shut_down

    async def async_run_in_executor[**P, R](
        self, func: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """Run a CPU- or I/O-bound callable in Home Assistant's executor pool."""
        if kwargs:
            bound = functools.partial(func, *args, **kwargs)
            result: R = await self.hass.async_add_executor_job(bound)
            return result
        result_pos: R = await self.hass.async_add_executor_job(func, *args)
        return result_pos

    def publish_fit_update(self, *, replan: bool = False) -> None:
        """Bump fit-sensor generation, optionally schedule replan, and notify."""
        self.fit_sensor_generation += 1
        if replan and self._is_setup_done:
            self._schedule_debounced_plan_tick(bypass_hysteresis=True)
        self._notify_listeners()

    def replace_engine(self, new_engine: twin_engine.DigitalTwinEngine) -> None:
        """Atomically swap the active digital-twin engine instance."""
        new_engine.ensure_param_epoch_gt(self.engine.param_epoch)
        self.engine = new_engine

    # --- Snapshot Publishing & Internal Async Helpers ---

    def _resolve_effective_mode(
        self,
        *,
        mode_state: ModeState | None = None,
        wp_cooling_active: bool | None = None,
    ) -> EffectiveModeSnapshot:
        cooling_active = (
            bool(wp_cooling_active)
            if wp_cooling_active is not None
            else bool(self.last_telemetry and self.last_telemetry.wp_cooling_active)
        )
        return mode_controller.resolve_effective_mode(
            mode_state or self.runtime_state.mode,
            wp_cooling_active=cooling_active,
        )

    def _build_snapshot(self) -> CoordinatorSnapshot:
        runtime = self.runtime_state
        effective_mode = self._resolve_effective_mode()
        last_plan = self._last_plan
        dhw_live = self._last_bundle.dhw_live if self._last_bundle is not None else None
        reference_utc = (
            self._last_now_utc
            if self._last_now_utc is not None
            else int(dt_util.utcnow().timestamp())
        )

        active_zone_overrides: dict[ZoneKey, ZoneOverride] = {
            override.zone_key: override
            for override in runtime.overrides.zone_overrides
            if (
                override.expires_at_utc is None
                or override.expires_at_utc > reference_utc
            )
        }
        dhw_active = bool(
            (
                runtime.active_control
                and self.hp_executor.primary_activity is PrimaryActivity.DHW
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
            control_intent=self.last_control_intent,
            tz_name=self.tz_name,
        )
        return CoordinatorSnapshot(
            wk=self.engine.get_zone_snapshot("wk"),
            kt=self.engine.get_zone_snapshot("kantoor"),
            mode=effective_mode,
            forecast_quality=forecast_quality,
            horizon_epex_settled_slots=(
                self.last_horizon.epex_settled_slots
                if self.last_horizon is not None
                else 0
            ),
            horizon_price_forecast_slots=(
                self.last_horizon.price_forecast_slots
                if self.last_horizon is not None
                else 0
            ),
            fit_sensor_generation=self.fit_sensor_generation,
            auto_calibrate_enabled=self.auto_calibrate_enabled,
            ringbuffer_rows=self.telemetry_store.row_count,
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
            zone_overrides=MappingProxyType(active_zone_overrides),
            mhi_override_active=mhi_override_active,
            mhi_override_until_utc=mhi_override_until_utc,
            heartbeat_utc=self.last_heartbeat_utc,
            status_summary_nl=status_summary_nl,
            last_legionella_60c_utc=runtime.dhw.last_legionella_60c_utc,
            dhw_active=dhw_active,
            legionella_active=legionella_active,
            zone_live_states=MappingProxyType(dict(self.last_live_zones)),
            tz_name=self.tz_name,
            eeprom_daily_cap=self.planner_options.eeprom_daily_cap,
            dhw_base_target_c=self.planner_options.dhw_base_target_c,
            last_dhw_completed_utc=runtime.dhw.last_dhw_completed_utc,
            t_dhw_top_c=(
                self.last_telemetry.dhw.t_top_c
                if self.last_telemetry is not None
                else None
            ),
            t_dhw_bot_c=(
                self.last_telemetry.dhw.t_bot_c
                if self.last_telemetry is not None
                else None
            ),
        )

    def _notify_listeners(self) -> None:
        self.async_set_updated_data(self._build_snapshot())

    def _spawn_debounced_runtime_save(self) -> None:
        self._spawn_background_task(
            self.async_persist_runtime_state(),
            f"{const.DOMAIN}_runtime_state_save",
        )

    def _schedule_rt_save_if_dirty(self) -> None:
        runtime_fingerprint = _persisted_runtime_fingerprint(self.runtime_state)
        if runtime_fingerprint != self._last_persisted_rt_fp:
            self.runtime_store.stage_dirty(self.runtime_state)
            if "runtime_save" not in self._named_unsubs:
                self._schedule_timer(
                    "runtime_save", 30.0, self._spawn_debounced_runtime_save
                )

    def _spawn_background_task(
        self, coro: Coroutine[Any, Any, object], name: str
    ) -> asyncio.Task[Any] | None:
        if self.is_shut_down():
            coro.close()
            return None
        try:
            task: asyncio.Task[Any] = self.entry.async_create_background_task(
                self.hass, coro, name=name
            )
        except RuntimeError:
            coro.close()
            return None
        self._background_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(done_task)
            if not done_task.cancelled():
                task_exc = done_task.exception()
                if task_exc is not None:
                    _LOGGER.warning(
                        "Background task '%s' failed: %s",
                        name,
                        task_exc,
                        exc_info=task_exc,
                    )

        task.add_done_callback(_on_done)
        return task

    def _set_named_unsub(self, name: str, unsub: CALLBACK_TYPE) -> None:
        self._cancel_named_unsub(name)
        self._named_unsubs[name] = unsub

    def _cancel_named_unsub(self, name: str) -> None:
        if (previous_unsub := self._named_unsubs.pop(name, None)) is not None:
            previous_unsub()

    def _schedule_timer(
        self, name: str, delay_s: float, on_fire: Callable[[], Any]
    ) -> None:
        self._cancel_named_unsub(name)
        if not self.is_shut_down():

            @callback
            def _fire(_now: datetime) -> None:
                self._named_unsubs.pop(name, None)
                if not self.is_shut_down():
                    on_fire()

            self._named_unsubs[name] = async_call_later(
                self.hass, max(0.0, float(delay_s)), _fire
            )

    def _schedule_debounced_plan_tick(
        self,
        *,
        delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S,
        bypass_hysteresis: bool = False,
    ) -> None:
        if bypass_hysteresis:
            self._pending_bypass_hysteresis = True
        if self._plan_tick_waiting_for_lock:
            self._cancel_named_unsub("plan_debounce")
            return

        def _run() -> None:
            if self._plan_tick_waiting_for_lock:
                return
            self._plan_tick_waiting_for_lock = True
            task = self._spawn_background_task(
                self._async_run_debounced_plan_tick(),
                f"{const.DOMAIN}_debounced_plan_tick",
            )
            if task is None:
                self._plan_tick_waiting_for_lock = False

        self._schedule_timer("plan_debounce", delay_s, _run)

    def _read_bundle(
        self,
        now_utc: int,
        mono_now: float,
        *,
        run_watchdog_check: bool = True,
    ) -> tuple[watchdog.WatchdogCheckResult, ha_reader.LiveTelemetryBundle]:
        self._last_now_utc = now_utc
        if run_watchdog_check or self.watchdog_manager.last_check is None:
            heated_zones = ha_reader.read_heated_zones(self.hass, self.entities)
            watchdog_result = self.watchdog_manager.check_1m(
                now_utc, mono_now, heated_zones=heated_zones
            )
        else:
            watchdog_result = self.watchdog_manager.last_check
        bundle = ha_reader.read_live_bundle(
            self.hass,
            self.entities,
            self.room_sensors,
            self.engine,
            now_utc=now_utc,
            stale_zones=watchdog_result.stale_zones,
            offline_manifolds=watchdog_result.offline_manifolds,
            unavailable_valve_zones=watchdog_result.unavailable_valve_zones,
            heishamon_online=watchdog_result.heishamon_online,
            override_state=self.runtime_state.overrides,
            last_raw_row=self.last_raw_row,
        )
        self._last_bundle = bundle
        self.last_telemetry = bundle.telemetry
        self.last_live_zones = bundle.live_zones
        return watchdog_result, bundle

    # --- Setup & Lifecycle ---

    async def _async_update_data(self) -> CoordinatorSnapshot:
        return self._build_snapshot()

    async def _async_load_local_config(self) -> None:
        config_path = Path(self.hass.config.path(house_config.LOCAL_CONFIG_FILENAME))
        try:
            (
                loaded_entities,
                loaded_room_sensors,
                loaded_ok,
            ) = await self.async_run_in_executor(_load_local_house_config, config_path)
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
        self.engine.update_pv_geometry(
            self.entities.pv_forecast_peak_kwp,
            self.entities.pv_forecast_tilt_deg,
            self.entities.pv_forecast_azimuth_deg,
        )

    @staticmethod
    def _restore_engine_state_sync(
        staging_engine: twin_engine.DigitalTwinEngine,
        engine_dict: Mapping[str, Any],
    ) -> twin_engine.DigitalTwinEngine:
        staging_engine.load_state_dict(engine_dict)
        staging_engine.episode_bank.to_dict()
        return staging_engine

    async def _async_restore_layer1_state(self) -> int:
        (
            state_payload,
            episodes_payload,
            _telemetry_stats,
            latest_row,
        ) = await self.persistence.async_load_all()
        if self.is_shut_down():
            return 0
        if latest_row is not None:
            self.last_raw_row = latest_row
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
            staging_engine = twin_engine.DigitalTwinEngine(
                flow_rates_l_min=dict(self.flow_rates_l_min),
                latitude_deg=self.engine.latitude_deg,
                longitude_deg=self.engine.longitude_deg,
                pv_peak_kwp=self.engine.pv_peak_kwp,
                pv_tilt_deg=self.engine.pv_tilt_deg,
                pv_azimuth_deg=self.engine.pv_azimuth_deg,
            )
            try:
                restored_engine: twin_engine.DigitalTwinEngine = (
                    await self.async_run_in_executor(
                        self._restore_engine_state_sync,
                        staging_engine,
                        engine_dict,
                    )
                )
            except Exception as err:
                _LOGGER.warning(
                    "Failed restoring engine state; continuing with priors: %s", err
                )
            else:
                if self.is_shut_down():
                    return saved_ts_utc
                self.replace_engine(restored_engine)
        if self.is_shut_down():
            return saved_ts_utc
        self.engine.update_flow_rates(self.flow_rates_l_min)
        self._layer1_restored = True
        return saved_ts_utc

    async def _async_restore_runtime_state(self, now_utc: int, t_mono: float) -> None:
        loaded_runtime = await self.runtime_store.async_load()
        if self.is_shut_down():
            return
        self.runtime_state = loaded_runtime
        self._last_persisted_rt_fp = _persisted_runtime_fingerprint(loaded_runtime)
        self.last_kpi_snapshot = kpi_tracker.build_kpi_snapshot(
            loaded_runtime.kpi,
            is_heating_mode=loaded_runtime.mode.system_mode is SystemMode.SLIM,
        )
        if self.hass.is_running:
            _, boot_bundle = self._read_bundle(now_utc, t_mono)
            self._restore_executor_from_live(now_utc, t_mono, boot_bundle)
        else:
            self._needs_live_restore = True
            self.hp_executor.restore_from_persistence(
                loaded_runtime.execution,
                now_utc,
                t_mono,
                live_telemetry=None,
            )
        self.mhi_guard.restore_override(
            loaded_runtime.overrides.mhi_override_until_utc,
            loaded_runtime.overrides.mhi_last_sent_cmd,
        )
        self._runtime_restored = True

    def _restore_executor_from_live(
        self,
        utc_now: int,
        t_mono: float,
        bundle: ha_reader.LiveTelemetryBundle,
    ) -> None:
        tel = bundle.telemetry
        self._prev_threeway_valve = tel.dhw.threeway_valve
        self.hp_executor.restore_from_persistence(
            self.runtime_state.execution,
            utc_now,
            t_mono,
            live_telemetry=tel,
        )
        if self.runtime_state.active_control:
            self.runtime_state = replace(
                self.runtime_state,
                execution=self.hp_executor.export_persistence(
                    utc_now=utc_now, mono_now=t_mono
                ),
            )
        self._needs_live_restore = False

    async def _async_setup_telemetry_and_eval_tasks(
        self, now_utc: int, t_mono: float
    ) -> None:
        aligned_now_utc = (now_utc // const.DT_STEP_S) * const.DT_STEP_S
        if self.telemetry_store.row_count == 0:
            backfill_task = self._spawn_background_task(
                maintenance.async_run_cold_start_maintenance(self),
                f"{const.DOMAIN}_cold_start_backfill",
            )
            self._backfill_task = backfill_task
            if backfill_task is not None:

                def _clear_backfill_task(done_task: asyncio.Task[Any]) -> None:
                    if self._backfill_task is done_task:
                        self._backfill_task = None

                backfill_task.add_done_callback(_clear_backfill_task)
            return

        gap_s = aligned_now_utc - self.telemetry_store.latest_ts_utc
        if (
            aligned_now_utc >= self.clock_guard.min_valid_utc
            and const.DT_STEP_S <= gap_s <= const.MAX_RESTART_BRIDGE_GAP_S
        ):
            bridged_window = self.accumulator.close_window(
                ts_utc=aligned_now_utc, t_mono=t_mono, window_dt=float(gap_s)
            )
            await self._async_apply_closed_window(
                bridged_window, float(gap_s), bridged=True
            )
            if self.is_shut_down():
                return
            self.clock_guard.record_bridged_utc(aligned_now_utc, t_mono)
        if (
            self.engine.get_zone_eval_report("wk") is not None
            and self.engine.get_zone_eval_report("kantoor") is not None
        ):
            self.fit_sensor_generation += 1
        else:
            self._spawn_background_task(
                maintenance.async_refresh_14d_eval(self, flush=False),
                f"{const.DOMAIN}_initial_eval_refresh",
            )

    @callback
    def _on_ha_started(self, _event: Event) -> None:
        self._named_unsubs.pop("start", None)
        if not self.is_shut_down():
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
            self._set_named_unsub(
                "presence",
                async_track_state_change_event(
                    self.hass,
                    [self.entities.presence_boolean],
                    self._async_on_presence_change,
                ),
            )
        self._set_named_unsub(
            "stop",
            self.hass.bus.async_listen_once(
                EVENT_HOMEASSISTANT_STOP, self._async_on_ha_stop
            ),
        )
        if self.last_control_intent is None and not self.is_shut_down():
            if not self.hass.is_running:
                _LOGGER.debug(
                    "Deferring initial planning until Home Assistant has started"
                )
                self._set_named_unsub(
                    "start",
                    self.hass.bus.async_listen_once(
                        EVENT_HOMEASSISTANT_STARTED, self._on_ha_started
                    ),
                )
            else:
                self._schedule_debounced_plan_tick(bypass_hysteresis=True)

    async def _async_setup(self) -> None:
        if self._is_setup_done or self.is_shut_down():
            return

        await self.async_run_in_executor(time_utils.get_zoneinfo, self.tz_name)
        if self.is_shut_down():
            return
        await self._async_load_local_config()
        if self.is_shut_down():
            return
        saved_ts_utc = await self._async_restore_layer1_state()
        if self.is_shut_down():
            return

        t_mono = time.monotonic()
        now_utc = int(dt_util.utcnow().timestamp())
        self._last_now_utc = now_utc
        self.clock_guard = clock.ClockJumpGuard(
            saved_wall_utc=max(saved_ts_utc, self.telemetry_store.latest_ts_utc),
            t_mono_start=t_mono,
        )
        self.accumulator.start()

        await self._async_restore_runtime_state(now_utc, t_mono)
        if self.is_shut_down():
            return
        await self._async_setup_telemetry_and_eval_tasks(now_utc, t_mono)
        if self.is_shut_down():
            return
        self._register_listeners_and_timers()
        self._is_setup_done = True

    # --- Timescale 1: 1-Minute Execution & 5 s Drain Follow-Up ---

    async def _async_on_1m_tick(self, now: datetime) -> None:
        if not self.hass.is_running:
            _LOGGER.debug("Skipping 1m execution tick while Home Assistant is starting")
            return
        await self.async_run_execution_tick(now_utc=int(now.timestamp()))

    def _compute_dt_exec_s(self, t_mono: float) -> int:
        dt_exec_s = (
            60
            if self._last_exec_mono is None
            else max(0, min(600, round(t_mono - self._last_exec_mono)))
        )
        self._last_exec_mono = t_mono
        return dt_exec_s

    def _read_live_epex_eur_kwh(self, now_utc: int) -> float | None:
        if (
            self.last_horizon is not None
            and self.last_horizon.has_live_epex_prices
            and self.last_horizon.slots
        ):
            current_quarter_utc = (int(now_utc) // const.DT_PLAN_S) * const.DT_PLAN_S
            for slot in self.last_horizon.slots:
                if slot.ts_utc == current_quarter_utc:
                    if slot.price_source == "epex_settled":
                        return float(slot.p_kaal_eur_kwh)
                    break
            else:
                first_slot = self.last_horizon.slots[0]
                if (
                    first_slot.price_source == "epex_settled"
                    and first_slot.ts_utc
                    <= now_utc
                    < first_slot.ts_utc + const.DT_PLAN_S
                ):
                    return float(first_slot.p_kaal_eur_kwh)
        live_price = ha_reader.read_float_state(
            self.hass, self.entities.epex_price_eur_kwh
        )
        if live_price is not None:
            return live_price
        return primitives.parse_finite_float(self.last_raw_row.get("epex_eur_kwh"))

    def _step_kpi(
        self,
        now_utc: int,
        dt_s: int,
        bundle: ha_reader.LiveTelemetryBundle,
        *,
        is_heating_mode: bool,
    ) -> tuple[KpiState, KpiSnapshot]:
        dhw_telemetry = bundle.telemetry.dhw
        wp_power_el_w = cop_model.corrected_wp_electrical_power_w(
            self.engine.cop_params,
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

        in_band: dict[ZoneKey, bool] = {}
        last_plan = self._last_plan
        if is_heating_mode and last_plan is not None:
            open_window_zones: set[ZoneKey] = set()
            if self.engine.get_zone_snapshot("wk").open_window_active:
                open_window_zones.add(ZoneKey.WK)
            if self.engine.get_zone_snapshot("kantoor").open_window_active:
                open_window_zones.add(ZoneKey.KANTOOR)
            in_band = kpi_tracker.evaluate_active_comfort_band(
                last_plan.zone_demands,
                bundle.live_zones,
                open_window_zones=open_window_zones,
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

    def _apply_rollback(self, failed_steps: frozenset[str]) -> None:
        if "mhi_ac" not in failed_steps:
            return
        self.mhi_guard.rollback_failed_command()
        next_mhi_last_sent_cmd = (
            self.mhi_guard.last_sent_cmd if self.runtime_state.active_control else None
        )
        self.runtime_state = replace(
            self.runtime_state,
            overrides=replace(
                self.runtime_state.overrides,
                mhi_override_until_utc=self.mhi_guard.override_until_utc,
                mhi_last_sent_cmd=next_mhi_last_sent_cmd,
            ),
        )

    def _evaluate_mode_step(
        self,
        runtime: RuntimePersistenceState,
        bundle: ha_reader.LiveTelemetryBundle,
        utc_now: int,
        dt_exec_s: int,
    ) -> tuple[ModeState, EffectiveModeSnapshot, bool]:
        current_quarter_utc = (utc_now // const.DT_PLAN_S) * const.DT_PLAN_S
        updated_ring = mode_controller.update_t_out_72h_ring(
            runtime.mode.t_out_72h_ring, current_quarter_utc, bundle.t_out_live_c
        )
        current_mode = (
            replace(runtime.mode, t_out_72h_ring=updated_ring)
            if updated_ring != runtime.mode.t_out_72h_ring
            else runtime.mode
        )
        last_plan = self._last_plan
        wk_demand = (
            last_plan.zone_demands.get(ZoneKey.WK) if last_plan is not None else None
        )
        wk_profile = self.planner_options.zone_profiles.get(
            ZoneKey.WK, default_zone_profiles()[ZoneKey.WK]
        )
        t_set_wk_c = (
            wk_demand.t_set_c
            if isinstance(wk_demand, ActiveTarget)
            else wk_profile.comfort_temp_c
        )
        mode_result = mode_controller.evaluate_mode_step(
            current_mode,
            self.planner_options,
            wp_cooling_active=bundle.telemetry.wp_cooling_active,
            t_air_wk_c=bundle.telemetry.t_air_by_zone.get(ZoneKey.WK),
            t_set_wk_c=t_set_wk_c,
            now_utc=utc_now,
            wk_cold_streak_s=self._wk_cold_streak_s,
            dt_s=dt_exec_s,
        )
        self._wk_cold_streak_s = mode_result.wk_cold_streak_s
        mode_changed = (
            mode_result.mode_state.system_mode is not current_mode.system_mode
        )
        next_mode = mode_result.mode_state
        effective_mode = self._resolve_effective_mode(
            mode_state=next_mode,
            wp_cooling_active=bundle.telemetry.wp_cooling_active,
        )
        return next_mode, effective_mode, mode_changed

    def _step_control_logic(
        self,
        effective_mode: EffectiveModeSnapshot,
        watchdog_result: watchdog.WatchdogCheckResult,
        bundle: ha_reader.LiveTelemetryBundle,
        guests_dhw: dhw_planner.GuestsDhwResolution,
        *,
        utc_now: int,
        t_mono: float,
        dt_exec_s: int,
        tank_just_completed: bool,
    ) -> _ControlStepOutcome:
        runtime = self.runtime_state
        if not runtime.active_control:
            return _ControlStepOutcome(
                step_plan=None,
                dhw_runtime=sonoff_guard.update_passive_dhw_streaks(
                    runtime.dhw,
                    bundle.telemetry.dhw,
                    dhw_target_c=guests_dhw.effective_target_c,
                    now_utc=utc_now,
                    dt_s=float(dt_exec_s),
                    tank_just_completed=tank_just_completed,
                ),
                execution_state=runtime.execution,
                overrides=runtime.overrides,
                critical_save=False,
            )

        base_intent = (
            self.last_control_intent
            if self.last_control_intent is not None
            else execution_pipeline.build_startup_hold_intent(
                utc_now,
                effective_mode,
                bundle.telemetry,
                primary_activity=self.hp_executor.primary_activity,
                runtime=runtime,
                options=self.planner_options,
            )
        )
        clear_ac_now = self._pending_clear_ac_override or base_intent.clear_ac_override
        self._pending_clear_ac_override = False
        if (
            self.last_control_intent is not None
            and self.last_control_intent.clear_ac_override
        ):
            self.last_control_intent = replace(
                self.last_control_intent, clear_ac_override=False
            )

        effective_intent = execution_pipeline.patch_1m_intent(
            base_intent,
            effective_mode,
            guests_dhw.pending_target_write_c,
            stale_zones=watchdog_result.stale_zones,
            unavailable_valve_zones=watchdog_result.unavailable_valve_zones,
            clear_ac_now=clear_ac_now,
            live_ac_mode=bundle.telemetry.ac_hvac_mode,
        )

        prev_saved_dhw = runtime.dhw.saved_dhw_target_c
        exec_res = execution_pipeline.step_domain_execution(
            self.hp_executor,
            self.mhi_guard,
            replace(runtime.dhw, saved_dhw_target_c=guests_dhw.saved_dhw_target_c),
            effective_intent,
            bundle.telemetry,
            self.planner_options,
            utc_now,
            t_mono,
            buffer_offsets=self.engine.buffer_offsets,
            dhw_target_c=guests_dhw.effective_target_c,
            dt_s=float(dt_exec_s),
            tank_just_completed=tank_just_completed,
        )
        step_plan = exec_res.step_plan
        has_eeprom_write = step_plan.wp_force_dhw_cmd or any(
            cmd is not None
            for cmd in (
                step_plan.wp_heatpump_cmd,
                step_plan.wp_z1_target_cmd,
                step_plan.wp_operating_mode_cmd,
                step_plan.wp_dhw_target_cmd,
            )
        )
        return _ControlStepOutcome(
            step_plan=step_plan,
            dhw_runtime=exec_res.dhw_runtime,
            execution_state=exec_res.execution_state,
            overrides=replace(
                runtime.overrides,
                mhi_override_until_utc=exec_res.mhi_override_until_utc,
                mhi_last_sent_cmd=exec_res.mhi_last_sent_cmd,
            ),
            critical_save=(
                has_eeprom_write
                or step_plan.sonoff_cmd is not None
                or exec_res.dhw_runtime.saved_dhw_target_c != prev_saved_dhw
            ),
        )

    def _maybe_schedule_lockout_replan(
        self,
        watchdog_result: watchdog.WatchdogCheckResult,
        bundle: ha_reader.LiveTelemetryBundle,
    ) -> None:
        intent = self.last_control_intent
        if intent is None or self._lockout_replan_for_intent is intent:
            return
        recovered_zones = [
            zone_key
            for zone_key, zone_intent in intent.zone_intents.items()
            if zone_intent.kind is ValveIntentKind.STALE_LOCKOUT
            and zone_key not in watchdog_result.stale_zones
            and zone_key not in watchdog_result.unavailable_valve_zones
            and zone_key.manifold_node_id not in watchdog_result.offline_manifolds
            and primitives.is_finite_float(bundle.telemetry.t_air_by_zone.get(zone_key))
        ]
        if not recovered_zones:
            return
        self._lockout_replan_for_intent = intent
        _LOGGER.info(
            "Zone(s) %s recovered from stale lockout; scheduling immediate replan",
            ", ".join(sorted(zone_key.value for zone_key in recovered_zones)),
        )
        self._schedule_debounced_plan_tick(delay_s=0.2, bypass_hysteresis=True)

    def _schedule_post_tick_actions(
        self,
        step_plan: ActuatorStepPlan | None,
        *,
        active_control_now: bool,
        critical_save: bool,
        mode_changed: bool,
    ) -> None:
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
                "drain_followup",
                max(0.05, step_plan.follow_up_delay_s),
                lambda: self._spawn_background_task(
                    self.async_run_execution_tick(),
                    f"{const.DOMAIN}_drain_followup_tick",
                ),
            )
        if mode_changed:
            self._plan_input_version += 1
            self._schedule_debounced_plan_tick(bypass_hysteresis=True)
        self._notify_listeners()

    async def async_run_execution_tick(
        self,
        *,
        now_utc: int | None = None,
        mono_now: float | None = None,
    ) -> ActuatorStepPlan | None:
        """Execute one 3-phase 1-minute (or 5 s drain) execution cycle."""
        async with self._execution_lock:
            if self.is_shut_down():
                return None
            utc_now = (
                int(now_utc)
                if now_utc is not None
                else int(dt_util.utcnow().timestamp())
            )
            t_mono = float(mono_now) if mono_now is not None else time.monotonic()
            dt_exec_s = self._compute_dt_exec_s(t_mono)

            runtime = mode_controller.prune_expired_runtime(self.runtime_state, utc_now)
            self.runtime_state = runtime
            watchdog_result, bundle = self._read_bundle(utc_now, t_mono)
            if self._needs_live_restore and self.hass.is_running:
                self._restore_executor_from_live(utc_now, t_mono, bundle)
                runtime = self.runtime_state
            current_mode, effective_mode, mode_changed = self._evaluate_mode_step(
                runtime, bundle, utc_now, dt_exec_s
            )
            guests_dhw = dhw_planner.resolve_guests_dhw_target(
                bundle.dhw_live,
                guests_active=current_mode.guests_active,
                guests_until_utc=current_mode.guests_until_utc,
                saved_dhw_target_c=runtime.dhw.saved_dhw_target_c,
                options=self.planner_options,
                now_utc=utc_now,
            )
            dhw_telemetry = bundle.telemetry.dhw
            tank_just_completed = (
                self._prev_threeway_valve == "Tank"
                and dhw_telemetry.threeway_valve == "Room"
            )
            self._prev_threeway_valve = dhw_telemetry.threeway_valve
            is_heating_mode = effective_mode.effective_mode is SystemMode.SLIM
            active_control_now = runtime.active_control

            outcome = self._step_control_logic(
                effective_mode,
                watchdog_result,
                bundle,
                guests_dhw,
                utc_now=utc_now,
                t_mono=t_mono,
                dt_exec_s=dt_exec_s,
                tank_just_completed=tank_just_completed,
            )
            critical_save = outcome.critical_save or mode_changed
            step_plan = outcome.step_plan
            new_kpi, kpi_snapshot = self._step_kpi(
                utc_now, dt_exec_s, bundle, is_heating_mode=is_heating_mode
            )
            self.runtime_state = replace(
                runtime,
                mode=current_mode,
                overrides=outcome.overrides,
                dhw=outcome.dhw_runtime,
                execution=outcome.execution_state,
                kpi=new_kpi,
            )
            self.last_step_plan = step_plan
            self.last_kpi_snapshot = kpi_snapshot
            self.last_heartbeat_utc = utc_now

            failed_steps: frozenset[str] = frozenset()
            if active_control_now and step_plan is not None:
                completed_steps: set[str] = set()
                try:
                    failed_steps = await self.actuator_adapter.async_apply(
                        step_plan,
                        live_telemetry=bundle.telemetry,
                        active_control=True,
                        completed_steps=completed_steps,
                    )
                except BaseException:
                    unconfirmed_steps = ha_actuator.ALL_STEP_BUCKETS - completed_steps
                    if unconfirmed_steps:
                        self._apply_rollback(unconfirmed_steps)
                    raise
            if active_control_now and failed_steps:
                self._apply_rollback(failed_steps)
            if self.is_shut_down():
                return step_plan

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
                    else ForecastQuality.FULL
                ),
                is_heating_season=is_heating_mode,
                active_control=active_control_now,
                is_summer=(effective_mode.effective_mode is SystemMode.ZOMER),
                suppress_forecast_outage=(
                    effective_mode.effective_mode is SystemMode.ZOMER
                ),
            )

            self._schedule_post_tick_actions(
                step_plan,
                active_control_now=active_control_now,
                critical_save=critical_save,
                mode_changed=mode_changed,
            )
            self._maybe_schedule_lockout_replan(watchdog_result, bundle)

        # Run repairs and persistence outside _execution_lock so disk I/O and
        # repair updates never block actuator ticks or nest _runtime_save_lock.
        problem_codes = self.watchdog_manager.reconcile_repairs(repair_signals)
        if not self.is_shut_down():
            if problem_codes != self.active_problem_codes:
                self.active_problem_codes = problem_codes
                self._notify_listeners()
            if critical_save:
                await self.async_persist_runtime_state()
        return step_plan

    # --- Timescale 3: 15-Minute Receding-Horizon Planning ---

    async def _async_on_15m_tick(self, now: datetime) -> None:
        if not self.hass.is_running:
            _LOGGER.debug("Deferring 15m plan tick while Home Assistant is starting")
            return
        await self.async_run_plan_tick(now_utc=int(now.timestamp()))

    def _retain_stale_forecast_cache(
        self,
        refreshed_cache: ForecastCacheSnapshot | None,
        *,
        jeroen_key_gen_snap: int,
    ) -> None:
        """Retain refreshed cache on a stale tick without reviving cleared keys."""
        current_runtime = self.runtime_state
        reconciled = refreshed_cache
        if reconciled is not None:
            if not self.forecast_fetcher.has_jeroen_api_key:
                reconciled = replace(
                    reconciled,
                    price_forecast_eur_kwh={},
                    price_forecast_fetched_utc=None,
                    price_forecast_rate_limit_reset_utc=None,
                )
            elif (
                self._jeroen_key_generation != jeroen_key_gen_snap
                and reconciled.price_forecast_rate_limit_reset_utc is not None
            ):
                reconciled = replace(
                    reconciled,
                    price_forecast_rate_limit_reset_utc=None,
                )
        if reconciled != current_runtime.forecast_cache:
            self.runtime_state = replace(current_runtime, forecast_cache=reconciled)
            self._schedule_rt_save_if_dirty()

    def _commit_plan_output(
        self,
        plan_output: planning_pipeline.PlanningPipelineOutput,
        *,
        runtime_snapshot: RuntimePersistenceState,
        refreshed_cache: ForecastCacheSnapshot | None,
        version_snap: int,
        jeroen_key_gen_snap: int,
        captured_epoch: int,
    ) -> ControlIntent | None:
        current_runtime = self.runtime_state
        if self._plan_input_version != version_snap:
            # Concurrent UI edit invalidated this plan; retain fresh cache and replan.
            self._retain_stale_forecast_cache(
                refreshed_cache, jeroen_key_gen_snap=jeroen_key_gen_snap
            )
            self._schedule_debounced_plan_tick(delay_s=0.2, bypass_hysteresis=True)
            return None

        self._last_plan = plan_output
        self.last_horizon = plan_output.horizon
        self.last_day_plan = plan_output.day_plan
        self.last_dhw_plan = plan_output.dhw_plan
        self.last_control_intent = plan_output.control_intent
        self._lockout_replan_for_intent = None

        next_hybrid_fan_mode: FanModeLiteral | None = (
            plan_output.office_intent.fan_mode
            if plan_output.office_intent.hvac_mode == "heat"
            else current_runtime.overrides.hybrid_last_fan_mode
        )
        next_overrides = replace(
            current_runtime.overrides,
            hybrid_last_fan_mode=next_hybrid_fan_mode,
        )
        next_dhw = (
            replace(
                current_runtime.dhw,
                saved_dhw_target_c=plan_output.guests_dhw_resolution.saved_dhw_target_c,
            )
            if (
                current_runtime.active_control
                and current_runtime.dhw.saved_dhw_target_c
                == runtime_snapshot.dhw.saved_dhw_target_c
            )
            else current_runtime.dhw
        )
        self.runtime_state = replace(
            current_runtime,
            overrides=next_overrides,
            dhw=next_dhw,
            forecast_cache=refreshed_cache,
        )
        self._schedule_rt_save_if_dirty()
        if self.engine.param_epoch != captured_epoch:
            self._schedule_debounced_plan_tick(delay_s=0.5, bypass_hysteresis=True)
        self._notify_listeners()
        return plan_output.control_intent

    async def _async_run_debounced_plan_tick(self) -> None:
        if not self.hass.is_running or self.is_shut_down():
            self._plan_tick_waiting_for_lock = False
            self._lockout_replan_for_intent = None
            return
        try:
            await self._planner_lock.acquire()
        except BaseException:
            self._plan_tick_waiting_for_lock = False
            self._lockout_replan_for_intent = None
            raise
        self._plan_tick_waiting_for_lock = False
        try:
            should_bypass = self._pending_bypass_hysteresis
            self._pending_bypass_hysteresis = False
            await self._async_run_plan_tick_locked(bypass_hysteresis=should_bypass)
        except BaseException:
            self._lockout_replan_for_intent = None
            raise
        finally:
            self._planner_lock.release()

    async def async_run_plan_tick(
        self,
        *,
        now_utc: int | None = None,
        bypass_hysteresis: bool = False,
        refresh_forecasts: bool = True,
    ) -> ControlIntent | None:
        """Run one 3-phase 15-minute receding-horizon planning cycle."""
        async with self._planner_lock:
            return await self._async_run_plan_tick_locked(
                now_utc=now_utc,
                bypass_hysteresis=bypass_hysteresis,
                refresh_forecasts=refresh_forecasts,
            )

    async def _async_run_plan_tick_locked(
        self,
        *,
        now_utc: int | None = None,
        bypass_hysteresis: bool = False,
        refresh_forecasts: bool = True,
    ) -> ControlIntent | None:
        if self.is_shut_down():
            return None
        utc_now = (
            int(now_utc) if now_utc is not None else int(dt_util.utcnow().timestamp())
        )
        t_mono = time.monotonic()
        version_snap = self._plan_input_version
        jeroen_key_gen_snap = self._jeroen_key_generation
        twin_snap: contracts.ThermalTwinProtocol = (
            self.engine.capture_planning_snapshot()
        )
        captured_epoch = twin_snap.param_epoch
        runtime_snapshot = mode_controller.prune_expired_runtime(
            self.runtime_state, utc_now
        )
        self.runtime_state = runtime_snapshot
        options_snapshot = self.planner_options
        _, bundle = self._read_bundle(utc_now, t_mono, run_watchdog_check=False)

        cv_state = execution_pipeline.resolve_active_cv_state(
            runtime_snapshot,
            bundle.telemetry,
            options_snapshot,
            self.hp_executor.primary_activity,
            utc_now,
        )
        refreshed_cache: ForecastCacheSnapshot | None = (
            await self.forecast_fetcher.async_refresh_cache(
                runtime_snapshot.forecast_cache,
                now_utc=utc_now,
                schedule_entity_ids=_collect_schedule_entity_ids(options_snapshot),
                fetch_epex=(
                    options_snapshot.optimization_goal is OptimizationGoal.EPEX
                ),
            )
            if refresh_forecasts
            else runtime_snapshot.forecast_cache
        )
        if self.is_shut_down():
            return None
        if self._plan_input_version != version_snap:
            self._retain_stale_forecast_cache(
                refreshed_cache, jeroen_key_gen_snap=jeroen_key_gen_snap
            )
            self._schedule_debounced_plan_tick(delay_s=0.2, bypass_hysteresis=True)
            return None

        prev_plan = self._last_plan
        t_buf_raw = bundle.telemetry.t_buf_top_raw_c
        pipeline_input = planning_pipeline.PlanningPipelineInput(
            now_utc=utc_now,
            twin=twin_snap,
            runtime=replace(runtime_snapshot, forecast_cache=refreshed_cache),
            options=options_snapshot,
            ha_workday_today=self.forecast_fetcher.read_workday_today(),
            live_zones=bundle.live_zones,
            dhw_live=bundle.dhw_live,
            t_out_live_c=bundle.t_out_live_c,
            t_buf_top_cal_c=(
                t_buf_raw + self.engine.buffer_offsets.buf_top_offset_c
                if t_buf_raw is not None
                else None
            ),
            wp_cooling_active=bundle.telemetry.wp_cooling_active,
            wp_cv_running_now=cv_state.wp_cv_running_now,
            active_cv_t_sup_c=cv_state.active_cv_t_sup_c,
            remaining_min_run_slots=cv_state.remaining_min_run_slots,
            remaining_min_off_slots=cv_state.remaining_min_off_slots,
            current_screen_small_pos=bundle.screen_small_pos,
            current_screen_large_pos=bundle.screen_large_pos,
            q_int_kt_now_w=bundle.q_int_kt_w,
            ac_defrosting=bundle.telemetry.ac_defrosting,
            was_solo_active=(
                dict(prev_plan.solo_active_zones) if prev_plan is not None else {}
            ),
            prev_office_intent=(
                prev_plan.office_intent if prev_plan is not None else None
            ),
            previous_plan=self.last_day_plan,
            previous_dhw_plan=self.last_dhw_plan,
            bypass_hysteresis=bool(bypass_hysteresis)
            or (
                refresh_forecasts
                and self.forecast_fetcher.last_epex_newly_covered_tomorrow
            ),
            lat_deg=self.forecast_fetcher.lat_deg,
            lon_deg=self.forecast_fetcher.lon_deg,
            ac_available=bundle.telemetry.ac_hvac_mode is not None,
            tz_name=self.tz_name,
        )
        plan_output: planning_pipeline.PlanningPipelineOutput = (
            await self.async_run_in_executor(
                planning_pipeline.run_planning_pipeline,
                pipeline_input,
            )
        )
        if self.is_shut_down():
            return None
        return self._commit_plan_output(
            plan_output,
            runtime_snapshot=runtime_snapshot,
            refreshed_cache=refreshed_cache,
            version_snap=version_snap,
            jeroen_key_gen_snap=jeroen_key_gen_snap,
            captured_epoch=captured_epoch,
        )

    # --- Timescale 2: 5-Minute Digital Twin Tick ---

    async def _async_apply_closed_window(
        self,
        closed: accumulator_core.WindowCloseResult,
        step_dt_s: float,
        *,
        bridged: bool = False,
    ) -> dict[str, float | int] | None:
        async with self._window_apply_lock:
            if self.is_shut_down():
                return None
            raw_row = closed.raw_row
            if bridged:
                raw_row["flags"] = int(raw_row["flags"]) | const.FLAG_GAP_BRIDGED
            floor_cooling_flag = bool(int(raw_row["flags"]) & const.FLAG_FLOOR_COOL)
            effective_mode = self._resolve_effective_mode(
                wp_cooling_active=floor_cooling_flag
            )
            if effective_mode.effective_mode is SystemMode.ZOMER:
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
            self.last_raw_row = raw_row
            try:
                await self.telemetry_store.async_append_row(raw_row)
            except TelemetryStorageError as err:
                _LOGGER.warning(
                    "Failed persisting 5m telemetry row (ts=%d) to SQLite: %s",
                    int(raw_row.get("ts_utc", 0) or 0),
                    err,
                )
            return raw_row

    async def _async_on_5m_tick(self, now: datetime) -> None:
        if self.is_shut_down():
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
        prev_ts_utc = max(
            self.telemetry_store.latest_ts_utc,
            int(self.last_raw_row.get("ts_utc", 0) or 0),
        )
        if prev_ts_utc > 0 and ts_utc > prev_ts_utc:
            elapsed_utc_s = ts_utc - prev_ts_utc
            step_dt_s = (
                float(const.DT_STEP_S) if elapsed_utc_s <= 330 else float(elapsed_utc_s)
            )
        elif dt_mono <= 330.0:
            step_dt_s = float(const.DT_STEP_S)
        elif dt_mono <= const.MAX_RESTART_BRIDGE_GAP_S:
            step_dt_s = float(round(dt_mono))
        else:
            step_dt_s = dt_mono

        raw_row = await self._async_apply_closed_window(closed_window, step_dt_s)
        if self.is_shut_down():
            return
        if raw_row is not None:
            t_dak_c = primitives.parse_finite_float(raw_row.get("t_out_dak_c"))
            t_weather_c = primitives.parse_finite_float(raw_row.get("t_out_weather_c"))
            t_hm_c = primitives.parse_finite_float(raw_row.get("t_out_hm_c"))
            if t_dak_c is not None or t_weather_c is not None or t_hm_c is not None:
                t_out_c = solar_weather.select_outdoor_temp(
                    ts_utc=ts_utc,
                    t_dak_c=t_dak_c,
                    t_weather_c=t_weather_c,
                    t_hm_ema_c=t_hm_c,
                    lat_deg=self.engine.latitude_deg,
                    lon_deg=self.engine.longitude_deg,
                )
                current_quarter_utc = (ts_utc // const.DT_PLAN_S) * const.DT_PLAN_S
                new_ring = mode_controller.update_t_out_72h_ring(
                    self.runtime_state.mode.t_out_72h_ring,
                    current_quarter_utc,
                    t_out_c,
                )
                if new_ring != self.runtime_state.mode.t_out_72h_ring:
                    self._replace_mode(
                        replace(self.runtime_state.mode, t_out_72h_ring=new_ring)
                    )
        self._notify_listeners()

    # --- 2-Way Presence Sync & UI Mutators ---

    async def _async_on_presence_change(self, event: Event) -> None:
        # Guard against self-echoes with both context IDs (exact match) and a
        # 3 s window (covers HA/integration updates that drop our context ID).
        if (
            self.is_shut_down()
            or time.monotonic() < self._presence_sync_suppress_until_mono
        ):
            return
        event_context = event.context
        if event_context is not None and event_context.id in self._own_sync_context_ids:
            return
        new_state = (
            event.data.get("new_state") if isinstance(event.data, Mapping) else None
        )
        new_state_str = (
            str(new_state.state).strip().lower() if new_state is not None else ""
        )
        if new_state_str not in ("on", "off"):
            return

        should_save = False
        utc_now = int(dt_util.utcnow().timestamp())
        self._last_now_utc = utc_now
        current_mode = self.runtime_state.mode
        if (
            new_state_str == "off"
            and current_mode.system_mode is not SystemMode.AFWEZIG
        ):
            updated_mode = mode_controller.apply_manual_mode_selection(
                current_mode, SystemMode.AFWEZIG, utc_now
            )
            self.runtime_state = replace(self.runtime_state, mode=updated_mode)
            should_save = True
        elif new_state_str == "on" and current_mode.system_mode is SystemMode.AFWEZIG:
            restored_mode = (
                current_mode.previous_non_away_mode
                if current_mode.previous_non_away_mode is not SystemMode.AFWEZIG
                else SystemMode.SLIM
            )
            t_air_wk_c = (
                self.last_telemetry.t_air_by_zone.get(ZoneKey.WK)
                if self.last_telemetry is not None
                else None
            )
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
        if should_save and not self.is_shut_down():
            await self.async_persist_runtime_state()

    async def _async_sync_presence_entity(self, *, present: bool) -> None:
        entity_id = self.entities.presence_boolean
        if (
            not self.runtime_state.active_control
            or not entity_id
            or ha_reader.read_bool_state(self.hass, entity_id) is present
        ):
            return
        ha_context = Context()
        self._own_sync_context_ids.append(ha_context.id)
        self._presence_sync_suppress_until_mono = (
            time.monotonic() + _PRESENCE_SYNC_SUPPRESS_S
        )
        service_name = "turn_on" if present else "turn_off"
        try:
            await self.hass.services.async_call(
                "input_boolean",
                service_name,
                {"entity_id": entity_id},
                blocking=False,
                context=ha_context,
            )
        except Exception as err:
            _LOGGER.warning("Failed syncing %s -> %s: %s", entity_id, service_name, err)

    def _replace_mode(self, mode: ModeState) -> None:
        self.runtime_state = replace(self.runtime_state, mode=mode)

    def _mark_ui_changed(self, *, delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S) -> None:
        self._plan_input_version += 1
        self._schedule_debounced_plan_tick(delay_s=delay_s, bypass_hysteresis=True)
        self._notify_listeners()

    async def _async_ui_edit(
        self,
        mutator: Callable[[int], None],
        *,
        delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S,
        serialize_execution: bool = False,
    ) -> None:
        lock_ctx: contextlib.AbstractAsyncContextManager[object] = (
            self._execution_lock if serialize_execution else contextlib.nullcontext()
        )
        async with lock_ctx:
            utc_now = int(dt_util.utcnow().timestamp())
            self._last_now_utc = utc_now
            mutator(utc_now)
            self._mark_ui_changed(delay_s=delay_s)
        await self.async_persist_runtime_state()

    def _set_zone_override(
        self,
        zone_key: ZoneKey,
        new_override: ZoneOverride | None,
        *,
        clear_mhi: bool = False,
        clear_only_cls: type[ZoneOverride] | None = None,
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

    async def async_set_system_mode(self, mode: SystemMode | str) -> None:
        """Switch top-level `SystemMode` (`slim`/`afwezig`/`zomer`)."""
        target_mode = SystemMode(mode)
        sync_present: bool | None = None

        def _apply(utc_now: int) -> None:
            nonlocal sync_present
            was_away = self.runtime_state.mode.system_mode is SystemMode.AFWEZIG
            updated_mode = mode_controller.apply_manual_mode_selection(
                self.runtime_state.mode, target_mode, utc_now
            )
            self._wk_cold_streak_s = 0
            self.runtime_state = replace(self.runtime_state, mode=updated_mode)
            if self.runtime_state.active_control:
                if target_mode is SystemMode.AFWEZIG:
                    sync_present = False
                elif was_away:
                    sync_present = True

        await self._async_ui_edit(_apply)
        if sync_present is not None:
            await self._async_sync_presence_entity(present=sync_present)

    async def async_set_comfort_value(self, ct_per_h: float) -> None:
        """Update comfort weighting slider `[5.0, 100.0] ct/(°C²·h)`."""
        if not primitives.is_finite_float(ct_per_h):
            raise ValueError(f"Invalid comfort value: {ct_per_h!r}")
        clamped_ct_per_h = max(
            const.COMFORT_VALUE_MIN_CT_H,
            min(const.COMFORT_VALUE_MAX_CT_H, float(ct_per_h)),
        )

        def _apply_comfort_value(_utc_now: int) -> None:
            self._replace_mode(
                replace(
                    self.runtime_state.mode,
                    comfort_value_ct_per_c2h=clamped_ct_per_h,
                )
            )

        await self._async_ui_edit(_apply_comfort_value)

    async def async_set_active_control(self, *, enabled: bool) -> None:
        """Toggle active hardware control; `False -> True` reconciles live executor."""
        new_active = bool(enabled)
        async with self._execution_lock:
            was_active = self.runtime_state.active_control
            if was_active and not new_active:
                self._cancel_named_unsub("drain_followup")
                self.last_step_plan = None
                self._pending_clear_ac_override = False
                self._needs_live_restore = False
                clean_execution = replace(
                    self.runtime_state.execution,
                    wp_currently_running=False,
                    run_started_utc=None,
                    harvest_started_utc=None,
                    harvest_stopped_utc=None,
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
                t_mono = time.monotonic()
                _, live_bundle = self._read_bundle(utc_now, t_mono)
                self._restore_executor_from_live(utc_now, t_mono, live_bundle)
                self.mhi_guard.restore_override(
                    self.runtime_state.overrides.mhi_override_until_utc,
                    self.runtime_state.overrides.mhi_last_sent_cmd,
                )
                self._mark_ui_changed(delay_s=0.5)
            else:
                self._notify_listeners()
        await self.async_persist_runtime_state()

    async def async_set_guests(
        self, *, enabled: bool, until_utc: int | None = None
    ) -> None:
        """Toggle Guest mode; clear when `until_utc` is in the past."""

        def _apply_guests(utc_now: int) -> None:
            if not enabled:
                self._replace_mode(
                    replace(
                        self.runtime_state.mode,
                        guests_active=False,
                        guests_until_utc=None,
                    )
                )
                return
            candidate = (
                int(until_utc)
                if until_utc is not None
                else self.runtime_state.mode.guests_until_utc
            )
            valid_until = (
                candidate if candidate is not None and candidate > utc_now else None
            )
            resolved_enabled = (
                valid_until is not None if until_utc is not None else True
            )
            self._replace_mode(
                replace(
                    self.runtime_state.mode,
                    guests_active=resolved_enabled,
                    guests_until_utc=valid_until,
                )
            )

        await self._async_ui_edit(_apply_guests)

    async def async_set_vacation_return(self, return_utc: int | None) -> None:
        """Set a future vacation return timestamp, or clear it when `None`/past."""

        def _apply_vacation_return(utc_now: int) -> None:
            self._replace_mode(
                replace(
                    self.runtime_state.mode,
                    vacation_return_utc=(
                        int(return_utc)
                        if return_utc is not None and int(return_utc) > utc_now
                        else None
                    ),
                )
            )

        await self._async_ui_edit(_apply_vacation_return)

    async def _async_edit_zone_override(
        self,
        zone_key: ZoneKey | str,
        build_override: Callable[[ZoneKey, int, int], ZoneOverride | None],
        *,
        clear_mhi: bool = False,
        clear_only_cls: type[ZoneOverride] | None = None,
    ) -> None:
        resolved_zone = ZoneKey(zone_key)
        should_clear_mhi = clear_mhi and resolved_zone is ZoneKey.KANTOOR

        def _apply(utc_now: int) -> None:
            expires = compute_next_2300_local_utc(utc_now, tz_name=self.tz_name)
            self._set_zone_override(
                resolved_zone,
                build_override(resolved_zone, utc_now, expires),
                clear_mhi=should_clear_mhi,
                clear_only_cls=clear_only_cls,
            )

        # Serialize MHI clears under _execution_lock so an in-flight tick cannot
        # overwrite the cleared guard state or miss _pending_clear_ac_override.
        await self._async_ui_edit(_apply, serialize_execution=should_clear_mhi)

    async def async_set_zone_override(
        self, zone_key: ZoneKey | str, temp_c: float
    ) -> None:
        """Set manual temperature override until local 23:00 (clears MHI on kantoor)."""
        if not primitives.is_finite_float(temp_c):
            raise ValueError(f"Invalid target temperature: {temp_c!r}")
        clamped = max(15.0, min(24.0, float(temp_c)))
        await self._async_edit_zone_override(
            zone_key,
            lambda zk, now, exp: ManualTempOverride(zk, clamped, now, exp),
            clear_mhi=True,
        )

    async def async_set_zone_preset(
        self, zone_key: ZoneKey | str, preset: Literal["none", "boost"]
    ) -> None:
        """Toggle `'boost'` (*Nu warm*, until 23:00) or `'none'` for `zone_key`."""
        if preset not in ("none", "boost"):
            raise ValueError(f"Invalid preset mode: {preset!r}")

        def _build(zk: ZoneKey, now: int, exp: int) -> ZoneOverride | None:
            if preset != "boost":
                return None
            profile = self.planner_options.zone_profiles.get(
                zk, default_zone_profiles()[zk]
            )
            return BoostOverride(zk, float(profile.comfort_temp_c), now, exp)

        await self._async_edit_zone_override(
            zone_key,
            _build,
            clear_mhi=(preset == "boost"),
            clear_only_cls=BoostOverride,
        )

    async def async_set_zone_hvac_mode(
        self, zone_key: ZoneKey | str, hvac_mode: Literal["heat", "off"]
    ) -> None:
        """Set a zone thermostat to `'heat'` or `'off'` (until local 23:00)."""
        if hvac_mode not in ("heat", "off"):
            raise ValueError(f"Invalid hvac_mode: {hvac_mode!r}")
        await self._async_edit_zone_override(
            zone_key,
            lambda zk, now, exp: (
                ManualOffOverride(zk, now, exp) if hvac_mode == "off" else None
            ),
            clear_mhi=(hvac_mode == "off"),
            clear_only_cls=ManualOffOverride,
        )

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

    def _apply_flows(self, flows: Mapping[str, float]) -> None:
        self.flow_rates_l_min = {
            group_key: float(
                flows.get(group_key, const.DEFAULT_FLOW_RATES_L_MIN[group_key])
            )
            for group_key in const.ALL_HYDRAULIC_GROUPS
        }
        self.engine.update_flow_rates(self.flow_rates_l_min)

    async def async_reload_options(self, options: Mapping[str, Any]) -> None:
        """Reload flows, `UserPlannerOptions`, and optional Jeroen.nl API key."""
        options_dict = dict(options) if isinstance(options, Mapping) else {}
        new_flow_rates = _extract_flow_rates_from_options(options_dict)
        new_planner_options = state_codec.decode_planner_options(options_dict)
        new_jeroen_key = _extract_jeroen_api_key(options_dict)
        self._apply_flows(new_flow_rates)
        self.planner_options = new_planner_options
        self.hp_executor.update_options(new_planner_options)
        key_changed = self.forecast_fetcher.set_jeroen_api_key(new_jeroen_key)
        if key_changed:
            self._jeroen_key_generation += 1
        updated_price_forecast_cache = False
        forecast_cache = self.runtime_state.forecast_cache
        if forecast_cache is not None:
            if new_jeroen_key is None and (
                forecast_cache.price_forecast_eur_kwh
                or forecast_cache.price_forecast_fetched_utc is not None
                or forecast_cache.price_forecast_rate_limit_reset_utc is not None
            ):
                self.runtime_state = replace(
                    self.runtime_state,
                    forecast_cache=replace(
                        forecast_cache,
                        price_forecast_eur_kwh={},
                        price_forecast_fetched_utc=None,
                        price_forecast_rate_limit_reset_utc=None,
                    ),
                )
                updated_price_forecast_cache = True
            elif (
                key_changed
                and new_jeroen_key is not None
                and forecast_cache.price_forecast_rate_limit_reset_utc is not None
            ):
                self.runtime_state = replace(
                    self.runtime_state,
                    forecast_cache=replace(
                        forecast_cache,
                        price_forecast_rate_limit_reset_utc=None,
                    ),
                )
                updated_price_forecast_cache = True
        self._mark_ui_changed()
        if not self.is_shut_down():
            await self.async_flush_storage()
            if updated_price_forecast_cache:
                await self.async_persist_runtime_state()

    # --- Twin Maintenance Delegation (`maintenance.py`) & Storage / Shutdown ---

    async def _async_on_6h_maintenance(self, _now: datetime) -> None:
        if self.is_shut_down():
            return
        try:
            await self.telemetry_store.async_prune_old_rows()
        except TelemetryStorageError as err:
            _LOGGER.warning(
                "Failed pruning old SQLite telemetry rows during 6h maintenance: %s",
                err,
            )
        if self.is_shut_down():
            return
        await maintenance.async_refresh_14d_eval(self, flush=True)

    async def _async_on_weekly_calibration_slot(self, now: datetime) -> None:
        if dt_util.as_local(now).weekday() == 6 and self.auto_calibrate_enabled:
            effective_mode = self._resolve_effective_mode()
            inhibit_reason = (
                "zomer_or_cooling"
                if effective_mode.effective_mode is SystemMode.ZOMER
                or effective_mode.cooling_active
                else None
            )
            await maintenance.async_run_calibration_job(
                self, mode="auto_weekly", inhibit_reason=inhibit_reason
            )

    async def async_set_auto_calibrate(
        self, *, enabled: bool, persist: bool = True
    ) -> None:
        """Toggle automatic weekly Sunday `03:15` MAP calibration."""
        self.auto_calibrate_enabled = bool(enabled)
        self.has_persisted_auto_cal_pref = True
        self._notify_listeners()
        if persist and not self.is_shut_down():
            await self.async_flush_storage()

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

    async def async_persist_runtime_state(self) -> None:
        """Persist `runtime_state` under `_runtime_save_lock`, coalescing edits."""
        async with self._runtime_save_lock:
            while True:
                self._cancel_named_unsub("runtime_save")
                runtime_snapshot = self.runtime_state
                runtime_fingerprint = _persisted_runtime_fingerprint(runtime_snapshot)
                await self.runtime_store.async_save(runtime_snapshot)
                self._last_persisted_rt_fp = runtime_fingerprint
                # Coalesce concurrent edits via frozen-dataclass identity.
                if self.runtime_state is runtime_snapshot:
                    return
                if self.is_shut_down():
                    return

    async def async_flush_storage(self) -> None:
        """Persist engine state & episode bank atomically under `_layer1_save_lock`."""
        async with self._layer1_save_lock:
            last_ts_utc = max(
                self.clock_guard.last_accepted_utc, self.telemetry_store.latest_ts_utc
            )
            auto_cal = self.auto_calibrate_enabled
            engine_state, episode_bank = persistence.capture_engine_snapshot(
                self.engine
            )
            await self.persistence.async_save_snapshot(
                last_ts_utc=last_ts_utc,
                auto_calibrate_enabled=auto_cal,
                engine_state=engine_state,
                episode_bank=episode_bank,
            )

    async def _async_on_ha_stop(self, _event: Event) -> None:
        self._named_unsubs.pop("stop", None)
        await self.async_shutdown()

    async def _async_drain_background_tasks(self) -> None:
        exempt_task_names = frozenset(
            {
                f"{const.DOMAIN}_drain_followup_tick",
                f"{const.DOMAIN}_runtime_state_save",
            }
        )
        try:
            tasks = list(
                dict.fromkeys(
                    candidate_task
                    for candidate_task in (
                        self._backfill_task,
                        *tuple(self._background_tasks),
                    )
                    if candidate_task is not None and not candidate_task.done()
                )
            )
            for task in tasks:
                # Let active pump-drain follow-ups and debounced runtime saves
                # finish cleanly within the shutdown timeout.
                if task.get_name() not in exempt_task_names:
                    task.cancel()
            if tasks:
                try:
                    done, pending = await asyncio.wait(
                        tasks, timeout=_SHUTDOWN_TASK_TIMEOUT_S
                    )
                except asyncio.CancelledError:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    raise
                for task in done:
                    if not task.cancelled():
                        task_exc = task.exception()
                        if isinstance(task_exc, Exception) and (
                            task in self._background_tasks
                            or task is self._backfill_task
                        ):
                            _LOGGER.warning(
                                "Background task '%s' failed during shutdown: %s",
                                task.get_name(),
                                task_exc,
                                exc_info=task_exc,
                            )
                if pending:
                    _LOGGER.warning(
                        "Timed out waiting %.1fs for %d background task(s) "
                        "during shutdown",
                        _SHUTDOWN_TASK_TIMEOUT_S,
                        len(pending),
                    )
                    for task in pending:
                        task.cancel()
        finally:
            self._backfill_task = None
            self._background_tasks.clear()

    async def async_shutdown(self) -> None:
        """Cancel timers/tasks, drain in-flight execution, snapshot, then flush."""
        self._is_shut_down = True
        async with self._shutdown_lock:
            if self._shutdown_completed:
                return
            self.accumulator.stop()
            while self._unsubs:
                self._unsubs.pop()()
            for unsub in list(self._named_unsubs.values()):
                unsub()
            self._named_unsubs.clear()
            await super().async_shutdown()
            await self._async_drain_background_tasks()

            # Drain in-flight execution ticks (including rollback) before snapshotting.
            async with self._execution_lock:
                self._is_shut_down = True
                runtime_snapshot = self.runtime_state
                layer1_restored = self._layer1_restored
                runtime_restored = self._runtime_restored

            # Drain any in-flight 5-minute window write before flushing/closing DB.
            async with self._window_apply_lock:
                pass

            async def _safe(coro: Awaitable[Any], label: str) -> None:
                try:
                    await coro
                except Exception as err:
                    _LOGGER.warning("%s: %s", label, err)

            if layer1_restored:
                await _safe(
                    self.async_flush_storage(),
                    "Error flushing twin storage on shutdown",
                )
            if runtime_restored:
                async with self._runtime_save_lock:
                    needs_runtime_save = (
                        self.runtime_store.is_dirty
                        or self.runtime_store.latest_state != runtime_snapshot
                    )
                    runtime_flush_coro: Awaitable[Any] = (
                        self.runtime_store.async_save(runtime_snapshot)
                        if needs_runtime_save
                        else self.runtime_store.async_flush()
                    )
                    await _safe(
                        runtime_flush_coro,
                        "Error flushing runtime control store on shutdown",
                    )
            try:
                self.watchdog_manager.clear_stale_repairs()
            except Exception as err:
                _LOGGER.debug("Skipping repair cleanup on shutdown: %s", err)
            self._shutdown_completed = True
