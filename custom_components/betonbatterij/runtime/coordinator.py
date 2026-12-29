"""Multi-rate Home Assistant coordinator for BetonBatterij.

Thin `DataUpdateCoordinator[CoordinatorSnapshot]` orchestrator owning lifecycle,
timers, UI mutators, presence sync, snapshot assembly, 5-minute window commits,
and locks while delegating 1-minute execution to `execution_runner.py`,
receding-horizon planning to `planning_runner.py`, and twin maintenance to
`maintenance.py`. Lock hierarchy: `_calibration_lock` (R1) >
`{PlanningRunner._lock, ExecutionRunner._lock}` (R2); coordinator leaf locks
`_window_apply_lock` and `_export_lock` serialize 5-minute window writes and
diagnostic file exports, while `ExecutionRunner`, `PlanningRunner`,
`RuntimeStateStore`, and `BetonBatterijPersistence` encapsulate their own
private `_lock` / `_save_lock` component-owned locks.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import replace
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
    hp_executor,
    mhi_ac_guard,
    mode_controller,
)
from ..domain.control_contracts import (
    ActuatorStepPlan,
    BoostOverride,
    ControlIntent,
    DayPlan,
    DhwPlan,
    EffectiveModeSnapshot,
    ExecutionTelemetry,
    FanModeLiteral,
    ForecastQuality,
    HorizonForecast,
    KpiSnapshot,
    ManualOffOverride,
    ManualTempOverride,
    ModeState,
    PrimaryActivity,
    RuntimePersistenceState,
    SystemMode,
    UserPlannerOptions,
    ZoneKey,
    ZoneLiveState,
    ZoneOverride,
    compute_next_2300_local_utc,
    default_zone_profiles,
)
from ..domain.physics import building, solar_weather
from ..domain.twin import engine as twin_engine
from ..telemetry import accumulator, accumulator_core, row_utils
from ..telemetry.telemetry_db import TelemetryStorageError
from . import (
    clock,
    execution_runner,
    forecast_fetcher,
    ha_actuator,
    ha_reader,
    maintenance,
    persistence,
    planning_runner,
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

__all__ = ["BetonBatterijCoordinator"]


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


def _extract_jeroen_api_key(options: Mapping[str, Any]) -> str | None:
    """Return trimmed non-empty Jeroen.nl API key from config entry options."""
    raw_key = options.get(const.CONF_JEROEN_API_KEY)
    if isinstance(raw_key, str):
        trimmed = raw_key.strip()
        if trimmed:
            return trimmed
    return None


class BetonBatterijCoordinator(DataUpdateCoordinator[CoordinatorSnapshot]):
    """Central multi-rate coordinator for BetonBatterij.

    Three-lock hierarchy on coordinator (strict acquisition order, no global
    processing lock; plus ``_shutdown_lock``):
    - R1 ``_calibration_lock``: Outermost batch lock serializing cold-start
      backfill, 3-phase MAP calibration, 14-day evaluation refresh, parameter
      rollback, and Day-1 reset (``maintenance.py``).
    - Leaf ``_window_apply_lock``: Serializes 5-minute window application and
      SQLite row persistence against cold-start backfill finalization
      (``_calibration_lock`` > ``_window_apply_lock``).
    - Leaf ``_export_lock``: Serializes diagnostic CSV/JSON exports to disk.

    Component-owned locks:
    - ``ExecutionRunner._lock`` (R2 in ``execution_runner.py``): Serializes
      1-minute / 5 s drain ticks, ``async_set_active_control``, MHI-clearing
      overrides (via ``_async_serialized_ui_edit``), and shutdown drain. Stays
      held across ``ActuatorAdapter.async_apply`` (bounded by the 20 s budget)
      and post-apply dispatch confirmation; non-conflicting UI edits skip it, and
      ``reconcile_repairs()`` / ``async_persist_runtime_state()`` run outside
      it so disk I/O never blocks execution.
    - ``PlanningRunner._lock`` (R2 in ``planning_runner.py``): Serializes
      15-minute receding-horizon planning ticks. Independent of
      ``ExecutionRunner._lock`` — never nested with it.
    - ``RuntimeStateStore._save_lock`` (leaf in ``persistence.py``, always
      acquired outside ``ExecutionRunner._lock``): Serializes coalesced atomic
      writes to ``betonbatterij.runtime_state``.
    - ``BetonBatterijPersistence._save_lock`` (leaf in ``persistence.py``,
      always acquired outside ``ExecutionRunner._lock``): Serializes writes to
      ``betonbatterij.state`` and ``betonbatterij.episode_bank``.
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
        self._planner = planning_runner.PlanningRunner(
            hass,
            self.entities,
            tz_name=self.tz_name,
            lat_deg=self.engine.latitude_deg,
            lon_deg=self.engine.longitude_deg,
            jeroen_api_key=_extract_jeroen_api_key(options),
        )
        self._executor = execution_runner.ExecutionRunner(
            hass,
            self.entities,
            self.planner_options,
            tz_name=self.tz_name,
        )
        self.watchdog_manager = watchdog.WatchdogManager(
            hass, self.entities, self.room_sensors
        )
        self.last_live_zones: dict[ZoneKey, ZoneLiveState] = {}

        self._calibration_lock = asyncio.Lock()
        self._window_apply_lock = asyncio.Lock()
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
        self._plan_tick_queued: bool = False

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

    @property
    def forecast_fetcher(self) -> forecast_fetcher.ForecastFetcher:
        """Forecast service fetcher owned by the planning runner."""
        return self._planner.forecast_fetcher

    @property
    def last_horizon(self) -> HorizonForecast | None:
        """Latest forecast horizon produced by the planning runner."""
        return self._planner.last_horizon

    @last_horizon.setter
    def last_horizon(self, value: HorizonForecast | None) -> None:
        self._planner.last_horizon = value

    @property
    def last_day_plan(self) -> DayPlan | None:
        """Latest day plan produced by the planning runner."""
        return self._planner.last_day_plan

    @property
    def last_dhw_plan(self) -> DhwPlan | None:
        """Latest DHW plan produced by the planning runner."""
        return self._planner.last_dhw_plan

    @property
    def last_control_intent(self) -> ControlIntent | None:
        """Latest control intent produced by the planning runner."""
        return self._planner.last_control_intent

    @last_control_intent.setter
    def last_control_intent(self, value: ControlIntent | None) -> None:
        self._planner.last_control_intent = value

    @property
    def actuator_adapter(self) -> ha_actuator.ActuatorAdapter:
        """Single-point actuator adapter owned by the execution runner."""
        return self._executor.actuator_adapter

    @property
    def hp_executor(self) -> hp_executor.HpExecutor:
        """Heat-pump executor owned by the execution runner."""
        return self._executor.hp_executor

    @property
    def mhi_guard(self) -> mhi_ac_guard.MhiAcGuard:
        """MHI split-AC override guard owned by the execution runner."""
        return self._executor.mhi_guard

    @property
    def last_step_plan(self) -> ActuatorStepPlan | None:
        """Latest actuator step plan produced by the execution runner."""
        return self._executor.last_step_plan

    @last_step_plan.setter
    def last_step_plan(self, value: ActuatorStepPlan | None) -> None:
        self._executor.last_step_plan = value

    @property
    def last_kpi_snapshot(self) -> KpiSnapshot | None:
        """Latest KPI snapshot produced by the execution runner."""
        return self._executor.last_kpi_snapshot

    @property
    def last_heartbeat_utc(self) -> int | None:
        """Latest 1-minute execution heartbeat timestamp in UTC seconds."""
        return self._executor.last_heartbeat_utc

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
            self._schedule_debounced_plan_tick()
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
        last_plan = self._planner.last_plan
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
        if (
            self.runtime_store.stage_if_dirty(self.runtime_state)
            and "runtime_save" not in self._named_unsubs
        ):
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
    ) -> None:
        if self._plan_tick_queued:
            self._cancel_named_unsub("plan_debounce")
            return

        def _run() -> None:
            if self._plan_tick_queued:
                return
            self._plan_tick_queued = True
            task = self._spawn_background_task(
                self._async_run_debounced_plan_tick(),
                f"{const.DOMAIN}_debounced_plan_tick",
            )
            if task is None:
                self._plan_tick_queued = False

        self._schedule_timer("plan_debounce", delay_s, _run)

    async def _async_run_debounced_plan_tick(self) -> None:
        if not self.hass.is_running or self.is_shut_down():
            self._plan_tick_queued = False
            self._planner.clear_lockout_replan()
            return
        acquired = False
        try:
            async with self._planner.session() as run_plan:
                acquired = True
                self._plan_tick_queued = False
                if not self.hass.is_running or self.is_shut_down():
                    self._planner.clear_lockout_replan()
                    return
                await self._async_execute_plan_session(run_plan, bypass_hysteresis=True)
        except BaseException:
            if not acquired:
                self._plan_tick_queued = False
                self._planner.clear_lockout_replan()
            raise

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
        self._planner.set_entities(self.entities)
        self._executor.set_entities(self.entities)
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
        boot_bundle: ha_reader.LiveTelemetryBundle | None = None
        if self.hass.is_running:
            _, boot_bundle = self._read_bundle(now_utc, t_mono)
        self.runtime_state = self._executor.restore_from_persistence(
            loaded_runtime,
            now_utc=now_utc,
            t_mono=t_mono,
            live_bundle=boot_bundle,
        )
        self._runtime_restored = True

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
            self._schedule_debounced_plan_tick(delay_s=5.0)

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
                self._schedule_debounced_plan_tick()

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

    def _build_execution_context(
        self,
        utc_now: int,
        t_mono: float,
        runtime: RuntimePersistenceState,
        watchdog_result: watchdog.WatchdogCheckResult,
        bundle: ha_reader.LiveTelemetryBundle,
    ) -> execution_runner.ExecutionTickContext:
        last_plan = self._planner.last_plan
        open_window_zones: set[ZoneKey] = set()
        if self.engine.get_zone_snapshot("wk").open_window_active:
            open_window_zones.add(ZoneKey.WK)
        if self.engine.get_zone_snapshot("kantoor").open_window_active:
            open_window_zones.add(ZoneKey.KANTOOR)
        return execution_runner.ExecutionTickContext(
            utc_now=utc_now,
            t_mono=t_mono,
            runtime=runtime,
            options=self.planner_options,
            watchdog_result=watchdog_result,
            bundle=bundle,
            last_control_intent=self.last_control_intent,
            last_plan_zone_demands=(
                last_plan.zone_demands if last_plan is not None else None
            ),
            cop_params=self.engine.cop_params,
            buffer_offsets=self.engine.buffer_offsets,
            open_window_zones=frozenset(open_window_zones),
            live_epex_eur_kwh=self._read_live_epex_eur_kwh(utc_now),
            ha_is_running=self.hass.is_running,
        )

    def _sync_live_mhi_last_sent_cmd(
        self, exec_session: execution_runner.ExecutionSession
    ) -> None:
        synced = exec_session.project_mhi_last_sent_cmd(
            self.runtime_state.overrides,
            active_control=self.runtime_state.active_control,
        )
        if synced is not self.runtime_state.overrides:
            self.runtime_state = replace(self.runtime_state, overrides=synced)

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
            self._planner.invalidate_inputs()
            self._schedule_debounced_plan_tick()
        self._notify_listeners()

    async def async_run_execution_tick(
        self,
        *,
        now_utc: int | None = None,
        mono_now: float | None = None,
    ) -> ActuatorStepPlan | None:
        """Execute one 3-phase 1-minute (or 5 s drain) execution cycle."""
        async with self._executor.session() as exec_session:
            if self.is_shut_down():
                return None
            utc_now = (
                int(now_utc)
                if now_utc is not None
                else int(dt_util.utcnow().timestamp())
            )
            t_mono = float(mono_now) if mono_now is not None else time.monotonic()

            runtime = mode_controller.prune_expired_runtime(self.runtime_state, utc_now)
            self.runtime_state = runtime
            watchdog_result, bundle = self._read_bundle(utc_now, t_mono)
            prepared = exec_session.prepare_tick(
                self._build_execution_context(
                    utc_now, t_mono, runtime, watchdog_result, bundle
                )
            )
            self.runtime_state = prepared.next_runtime_state
            if (
                prepared.consumed_intent_clear_ac
                and self.last_control_intent is not None
            ):
                self.last_control_intent = replace(
                    self.last_control_intent, clear_ac_override=False
                )

            if prepared.active_control_now and prepared.step_plan is not None:
                try:
                    await exec_session.async_apply(prepared)
                finally:
                    self._sync_live_mhi_last_sent_cmd(exec_session)
            if self.is_shut_down():
                return prepared.step_plan

            is_heating_mode = prepared.effective_mode.effective_mode is SystemMode.SLIM
            repair_signals = watchdog.RepairSignals(
                monotonic_s=t_mono,
                eeprom_writes_24h=(
                    prepared.step_plan.eeprom_writes_24h
                    if prepared.step_plan is not None
                    else 0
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
                active_control=prepared.active_control_now,
                is_summer=(prepared.effective_mode.effective_mode is SystemMode.ZOMER),
                suppress_forecast_outage=(
                    prepared.effective_mode.effective_mode is SystemMode.ZOMER
                ),
            )

            self._schedule_post_tick_actions(
                prepared.step_plan,
                active_control_now=prepared.active_control_now,
                critical_save=prepared.critical_save,
                mode_changed=prepared.mode_changed,
            )
            if self._planner.maybe_schedule_lockout_replan(watchdog_result, bundle):
                self._schedule_debounced_plan_tick(delay_s=0.2)

        # Run repairs and persistence outside ExecutionRunner's lock so disk I/O
        # and repair updates never block actuator ticks or nest the save lock.
        problem_codes = self.watchdog_manager.reconcile_repairs(repair_signals)
        if not self.is_shut_down():
            if problem_codes != self.active_problem_codes:
                self.active_problem_codes = problem_codes
                self._notify_listeners()
            if prepared.critical_save:
                await self.async_persist_runtime_state()
        return prepared.step_plan

    # --- Timescale 3: 15-Minute Receding-Horizon Planning ---

    async def _async_on_15m_tick(self, now: datetime) -> None:
        if not self.hass.is_running:
            _LOGGER.debug("Deferring 15m plan tick while Home Assistant is starting")
            return
        await self.async_run_plan_tick(now_utc=int(now.timestamp()))

    def _capture_planning_context(
        self, utc_now: int, t_mono: float
    ) -> planning_runner.PlanningContext:
        twin_snap: contracts.ThermalTwinProtocol = (
            self.engine.capture_planning_snapshot()
        )
        runtime_snapshot = mode_controller.prune_expired_runtime(
            self.runtime_state, utc_now
        )
        self.runtime_state = runtime_snapshot
        options_snapshot = self.planner_options
        _, bundle = self._read_bundle(utc_now, t_mono, run_watchdog_check=False)
        return planning_runner.PlanningContext(
            now_utc=utc_now,
            twin_snap=twin_snap,
            runtime_snapshot=runtime_snapshot,
            options_snapshot=options_snapshot,
            bundle=bundle,
            hp_primary_activity=self.hp_executor.primary_activity,
            buffer_offsets=self.engine.buffer_offsets,
        )

    def _apply_plan_commit(
        self, delta: planning_runner.PlanCommitDelta
    ) -> ControlIntent | None:
        current_runtime = self.runtime_state
        if delta.stale_only:
            if delta.refreshed_cache != current_runtime.forecast_cache:
                self.runtime_state = replace(
                    current_runtime, forecast_cache=delta.refreshed_cache
                )
                self._schedule_rt_save_if_dirty()
            self._schedule_debounced_plan_tick(delay_s=0.2)
            return None

        plan_output = delta.plan_output
        if plan_output is None:
            raise ValueError("Non-stale PlanCommitDelta must include plan_output")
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
                == delta.runtime_snapshot.dhw.saved_dhw_target_c
            )
            else current_runtime.dhw
        )
        self.runtime_state = replace(
            current_runtime,
            overrides=next_overrides,
            dhw=next_dhw,
            forecast_cache=delta.refreshed_cache,
        )
        self._schedule_rt_save_if_dirty()
        if self.engine.param_epoch != delta.captured_epoch:
            self._schedule_debounced_plan_tick(delay_s=0.5)
        self._notify_listeners()
        return plan_output.control_intent

    async def _async_execute_plan_session(
        self,
        run_plan: planning_runner.PlanSessionRun,
        *,
        now_utc: int | None = None,
        bypass_hysteresis: bool = False,
        refresh_forecasts: bool = True,
    ) -> ControlIntent | None:
        if self.is_shut_down() or self._planner.is_closed():
            return None
        utc_now = (
            int(now_utc) if now_utc is not None else int(dt_util.utcnow().timestamp())
        )
        ctx = self._capture_planning_context(utc_now, time.monotonic())
        delta = await run_plan(
            ctx,
            bypass_hysteresis=bypass_hysteresis,
            refresh_forecasts=refresh_forecasts,
        )
        if delta is None or self.is_shut_down():
            return None
        return self._apply_plan_commit(delta)

    async def async_run_plan_tick(
        self,
        *,
        now_utc: int | None = None,
        bypass_hysteresis: bool = False,
        refresh_forecasts: bool = True,
    ) -> ControlIntent | None:
        """Run one 3-phase 15-minute receding-horizon planning cycle."""
        async with self._planner.session() as run_plan:
            return await self._async_execute_plan_session(
                run_plan,
                now_utc=now_utc,
                bypass_hysteresis=bypass_hysteresis,
                refresh_forecasts=refresh_forecasts,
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
        self._planner.invalidate_inputs()
        self._schedule_debounced_plan_tick(delay_s=delay_s)
        self._notify_listeners()

    async def _async_ui_edit(
        self,
        mutator: Callable[[int], None],
        *,
        delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S,
    ) -> None:
        if self.is_shut_down():
            return
        utc_now = int(dt_util.utcnow().timestamp())
        self._last_now_utc = utc_now
        mutator(utc_now)
        self._mark_ui_changed(delay_s=delay_s)
        await self.async_persist_runtime_state()

    async def _async_serialized_ui_edit(
        self,
        mutator: Callable[[int, execution_runner.ExecutionSession], None],
        *,
        delay_s: float = _PLAN_DEBOUNCE_DEFAULT_S,
    ) -> None:
        if self.is_shut_down():
            return
        async with self._executor.session() as exec_session:
            if self.is_shut_down():
                return
            utc_now = int(dt_util.utcnow().timestamp())
            self._last_now_utc = utc_now
            mutator(utc_now, exec_session)
            self._mark_ui_changed(delay_s=delay_s)
        await self.async_persist_runtime_state()

    def _set_zone_override(
        self,
        zone_key: ZoneKey,
        new_override: ZoneOverride | None,
        *,
        mhi_clear_session: execution_runner.ExecutionSession | None = None,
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
        next_overrides = replace(current_overrides, zone_overrides=kept_overrides)
        if mhi_clear_session is not None:
            next_overrides = mhi_clear_session.clear_mhi_override(next_overrides)
        self.runtime_state = replace(self.runtime_state, overrides=next_overrides)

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
            self._executor.reset_wk_cold_streak()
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
        if self.is_shut_down():
            return
        new_active = bool(enabled)
        async with self._executor.session() as exec_session:
            if self.is_shut_down():
                return
            was_active = self.runtime_state.active_control
            if was_active and not new_active:
                self._cancel_named_unsub("drain_followup")
                self.runtime_state = exec_session.pause_control(self.runtime_state)
                self._mark_ui_changed(delay_s=0.5)
            elif not was_active and new_active:
                utc_now = int(dt_util.utcnow().timestamp())
                t_mono = time.monotonic()
                _, live_bundle = self._read_bundle(utc_now, t_mono)
                self.runtime_state = exec_session.resume_control(
                    self.runtime_state,
                    utc_now=utc_now,
                    t_mono=t_mono,
                    bundle=live_bundle,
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

        if should_clear_mhi:

            def _apply_with_mhi_clear(
                utc_now: int, exec_session: execution_runner.ExecutionSession
            ) -> None:
                expires = compute_next_2300_local_utc(utc_now, tz_name=self.tz_name)
                self._set_zone_override(
                    resolved_zone,
                    build_override(resolved_zone, utc_now, expires),
                    mhi_clear_session=exec_session,
                    clear_only_cls=clear_only_cls,
                )

            # Serialize MHI clears under ExecutionRunner's lock so an in-flight tick
            # cannot overwrite cleared guard state or miss _pending_clear_ac_override.
            await self._async_serialized_ui_edit(_apply_with_mhi_clear)
            return

        def _apply(utc_now: int) -> None:
            expires = compute_next_2300_local_utc(utc_now, tz_name=self.tz_name)
            self._set_zone_override(
                resolved_zone,
                build_override(resolved_zone, utc_now, expires),
                clear_only_cls=clear_only_cls,
            )

        await self._async_ui_edit(_apply)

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

        def _clear(
            _utc_now: int, exec_session: execution_runner.ExecutionSession
        ) -> None:
            cleared_overrides = exec_session.clear_mhi_override(
                replace(self.runtime_state.overrides, zone_overrides=())
            )
            self.runtime_state = replace(
                self.runtime_state,
                overrides=cleared_overrides,
            )

        await self._async_serialized_ui_edit(_clear, delay_s=0.5)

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
        self._executor.update_options(new_planner_options)
        key_changed = self._planner.set_jeroen_api_key(new_jeroen_key)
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
        """Persist `runtime_state`, cancelling any pending debounce timer."""
        self._cancel_named_unsub("runtime_save")
        await self.runtime_store.async_persist(self.runtime_state)
        if not self.runtime_store.is_dirty:
            self._cancel_named_unsub("runtime_save")

    async def async_flush_storage(self) -> None:
        """Capture and persist engine state & episode bank atomically."""
        last_ts_utc = max(
            self.clock_guard.last_accepted_utc, self.telemetry_store.latest_ts_utc
        )
        auto_cal = self.auto_calibrate_enabled
        engine_state, episode_bank = persistence.capture_engine_snapshot(self.engine)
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
        self._planner.close()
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
            async with self._executor.session():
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
                await _safe(
                    self.runtime_store.async_shutdown_flush(runtime_snapshot),
                    "Error flushing runtime control store on shutdown",
                )
            try:
                self.watchdog_manager.clear_stale_repairs()
            except Exception as err:
                _LOGGER.debug("Skipping repair cleanup on shutdown: %s", err)
            self._shutdown_completed = True
