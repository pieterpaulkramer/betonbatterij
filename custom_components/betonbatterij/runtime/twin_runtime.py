"""Callback-free digital-twin runtime encapsulating Layer-1 state and lock.

Owns the live `DigitalTwinEngine`, `BetonBatterijPersistence`,
`HATelemetryStore`, `HAWindowAccumulator`, `ClockJumpGuard`, `last_raw_row`,
`flow_rates_l_min`, entity/room-sensor config, and the shared `_lock`
(+ `_maintenance_waiters` + `_5m_tick_done`). Live 5-minute ticks skip cleanly
when maintenance holds or awaits `_lock`, while maintenance jobs acquire a
scoped `TwinMaintenanceSession` with waiter priority.

Intentionally callback-free and decoupled from `coordinator.py`,
`maintenance.py`, `planning_runner.py`, `execution_runner.py`, and
`mode_controller.py`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .. import const, house_config
from ..domain.twin import engine as twin_engine
from ..telemetry import accumulator, row_utils
from ..telemetry.telemetry_db import TelemetryStorageError
from . import clock, persistence

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from ..telemetry import accumulator_core
    from ..telemetry.telemetry_db import HATelemetryStore

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "TwinMaintenanceSession",
    "TwinRestoreResult",
    "TwinRuntime",
]


@dataclass(frozen=True, slots=True)
class TwinRestoreResult:
    """Outcome of restoring Layer-1 digital-twin state and SQLite telemetry."""

    layer1_restored: bool


class TwinMaintenanceSession:
    """Scoped maintenance handle valid only inside `maintenance_session()`."""

    __slots__ = ("_is_active", "_runtime")

    def __init__(
        self,
        runtime: TwinRuntime,
        *,
        is_active: Callable[[], bool],
    ) -> None:
        self._runtime = runtime
        self._is_active = is_active

    def _require_active(self) -> None:
        if not self._is_active():
            raise RuntimeError("Twin maintenance session is no longer active")

    def finalize_backfill_swap(
        self,
        staging_engine: twin_engine.DigitalTwinEngine,
        *,
        backfilled_rows: int,
        latest_ts_utc: int,
        latest_row: dict[str, float | int],
    ) -> None:
        """Install a reconstructed backfill engine and advance bridge state."""
        self._require_active()
        self._runtime._finalize_backfill_swap_locked(  # noqa: SLF001
            staging_engine,
            backfilled_rows=backfilled_rows,
            latest_ts_utc=latest_ts_utc,
            latest_row=latest_row,
        )


class TwinRuntime:
    """Encapsulated owner of Layer-1 digital-twin state, storage, and lock."""

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        flow_rates_l_min: Mapping[str, float],
        latitude_deg: float | None,
        longitude_deg: float | None,
        entities: house_config.HouseEntityConfig = house_config.HOUSE_ENTITIES,
        room_sensors: Mapping[str, house_config.RoomSensorConfig] | None = None,
    ) -> None:
        """Initialize twin engine, persistence stores, accumulator, and lock."""
        self._hass = hass
        self._flow_rates_l_min: dict[str, float] = dict(flow_rates_l_min)
        self._engine = twin_engine.DigitalTwinEngine(
            flow_rates_l_min=self._flow_rates_l_min,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
        )
        self._clock_guard = clock.ClockJumpGuard()
        self._persistence = persistence.BetonBatterijPersistence(hass)
        self._telemetry_store = self._persistence.telemetry_store
        self._entities = entities
        self._room_sensors: dict[str, house_config.RoomSensorConfig] = dict(
            house_config.ROOM_SENSORS if room_sensors is None else room_sensors
        )
        self._accumulator = accumulator.HAWindowAccumulator(
            hass, self._entities, self._room_sensors
        )
        self._last_raw_row: dict[str, float | int] = {}
        self._auto_calibrate_enabled: bool = True
        self._has_persisted_auto_cal_pref: bool = False

        self._lock = asyncio.Lock()
        self._maintenance_waiters: int = 0
        self._5m_tick_done = asyncio.Event()
        self._5m_tick_done.set()
        self._closed: bool = False

    # --- Read-Only State Accessors ---

    @property
    def engine(self) -> twin_engine.DigitalTwinEngine:
        """Active digital-twin engine."""
        return self._engine

    @property
    def persistence(self) -> persistence.BetonBatterijPersistence:
        """Layer-1 persistence coordinator (state, episode bank, telemetry DB)."""
        return self._persistence

    @property
    def telemetry_store(self) -> HATelemetryStore:
        """SQLite-backed 5-minute telemetry historian store."""
        return self._telemetry_store

    @property
    def accumulator(self) -> accumulator.HAWindowAccumulator:
        """Sub-5-minute state-change window accumulator."""
        return self._accumulator

    @property
    def clock_guard(self) -> clock.ClockJumpGuard:
        """Wall-clock jump guard tracking accepted 5-minute epochs."""
        return self._clock_guard

    @property
    def last_raw_row(self) -> dict[str, float | int]:
        """Most recently persisted or restored raw 5-minute telemetry row."""
        return self._last_raw_row

    @property
    def flow_rates_l_min(self) -> dict[str, float]:
        """Current hydraulic group flow rates in L/min."""
        return self._flow_rates_l_min

    @property
    def entities(self) -> house_config.HouseEntityConfig:
        """Configured Home Assistant entity IDs and PV geometry."""
        return self._entities

    @property
    def room_sensors(self) -> dict[str, house_config.RoomSensorConfig]:
        """Configured room temperature/humidity sensor definitions."""
        return self._room_sensors

    @property
    def auto_calibrate_enabled(self) -> bool:
        """Whether automatic weekly Sunday `03:15` calibration is enabled."""
        return self._auto_calibrate_enabled

    @property
    def has_persisted_auto_cal_pref(self) -> bool:
        """Whether an explicit auto-calibration preference has been persisted."""
        return self._has_persisted_auto_cal_pref

    def set_auto_calibrate(self, *, enabled: bool) -> None:
        """Update auto-calibration preference and mark it explicitly persisted."""
        self._auto_calibrate_enabled = bool(enabled)
        self._has_persisted_auto_cal_pref = True

    # --- Configuration & Lifecycle ---

    def configure_entities(
        self,
        entities: house_config.HouseEntityConfig,
        room_sensors: Mapping[str, house_config.RoomSensorConfig],
    ) -> None:
        """Update entity/sensor mappings on the accumulator and PV geometry."""
        self._entities = entities
        self._room_sensors = dict(room_sensors)
        self._accumulator.configure(self._entities, self._room_sensors)
        self._engine.update_pv_geometry(
            self._entities.pv_forecast_peak_kwp,
            self._entities.pv_forecast_tilt_deg,
            self._entities.pv_forecast_azimuth_deg,
        )

    def update_flow_rates(self, flows: Mapping[str, float]) -> None:
        """Normalize and apply hydraulic group flow rates to the engine."""
        self._flow_rates_l_min = {
            group_key: float(
                flows.get(group_key, const.DEFAULT_FLOW_RATES_L_MIN[group_key])
            )
            for group_key in const.ALL_HYDRAULIC_GROUPS
        }
        self._engine.update_flow_rates(self._flow_rates_l_min)

    async def async_update_flow_rates(self, flows: Mapping[str, float]) -> None:
        """Apply hydraulic group flow rates serialized under `_lock`."""
        async with self._lock:
            self.update_flow_rates(flows)

    def start_accumulator(self) -> None:
        """Start tracking live entity updates in the 5-minute accumulator."""
        self._accumulator.start()

    def is_closed(self) -> bool:
        """Return whether `mark_closing()` has been called."""
        return self._closed

    def mark_closing(self) -> None:
        """Mark runtime closing and stop the accumulator immediately."""
        self._closed = True
        self._accumulator.stop()

    async def async_drain_5m_tick(self) -> None:
        """Wait for an in-flight 5-minute commit without awaiting maintenance."""
        await self._5m_tick_done.wait()

    # --- Scoped Maintenance Session ---

    @asynccontextmanager
    async def maintenance_session(self) -> AsyncIterator[TwinMaintenanceSession]:
        """Acquire `_lock` with waiter priority over live 5-minute ticks."""
        self._maintenance_waiters += 1
        try:
            async with self._lock:
                active = True
                try:
                    yield TwinMaintenanceSession(self, is_active=lambda: active)
                finally:
                    active = False
        finally:
            self._maintenance_waiters -= 1

    def _replace_engine_locked(self, new_engine: twin_engine.DigitalTwinEngine) -> None:
        if new_engine.param_epoch <= self._engine.param_epoch:
            raise ValueError(
                f"Replacement engine param_epoch ({new_engine.param_epoch}) "
                f"must exceed current epoch ({self._engine.param_epoch})"
            )
        self._engine = new_engine

    def _finalize_backfill_swap_locked(
        self,
        staging_engine: twin_engine.DigitalTwinEngine,
        *,
        backfilled_rows: int,
        latest_ts_utc: int,
        latest_row: dict[str, float | int],
    ) -> None:
        _LOGGER.info(
            "BetonBatterij cold-start backfill completed: "
            "%d 5-minute rows reconstructed.",
            backfilled_rows,
        )
        staging_engine.update_flow_rates(self._flow_rates_l_min)
        self._replace_engine_locked(staging_engine)
        if latest_ts_utc > 0:
            self._clock_guard.record_bridged_utc(latest_ts_utc, time.monotonic())
        self._last_raw_row = latest_row

    # --- Layer-1 Restore, 5-Minute Tick, Flush & Prune ---

    @staticmethod
    def _restore_engine_state_sync(
        engine_dict: Mapping[str, Any],
        flow_rates_l_min: Mapping[str, float],
        latitude_deg: float,
        longitude_deg: float,
        pv_peak_kwp: float,
        pv_tilt_deg: float,
        pv_azimuth_deg: float,
        min_param_epoch: int,
    ) -> twin_engine.DigitalTwinEngine:
        return twin_engine.DigitalTwinEngine.from_state_dict(
            engine_dict,
            flow_rates_l_min=flow_rates_l_min,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
            pv_peak_kwp=pv_peak_kwp,
            pv_tilt_deg=pv_tilt_deg,
            pv_azimuth_deg=pv_azimuth_deg,
            min_param_epoch=min_param_epoch,
            warm_episode_cache=True,
        )

    async def async_restore_layer1(self) -> TwinRestoreResult:
        """Load persisted Layer-1 stores and initialize the clock guard."""
        (
            state_payload,
            episodes_payload,
            _telemetry_stats,
            latest_row,
        ) = await self._persistence.async_load_all()
        if self.is_closed():
            return TwinRestoreResult(layer1_restored=False)
        if isinstance(state_payload, Mapping):
            saved_ts_utc = int(state_payload.get("last_ts_utc", 0) or 0)
            engine_dict: dict[str, Any] = dict(state_payload.get("engine") or {})
        else:
            saved_ts_utc = 0
            engine_dict = {}

        auto_calibrate_enabled: bool | None = None
        if (
            isinstance(state_payload, Mapping)
            and "auto_calibrate_enabled" in state_payload
        ):
            auto_calibrate_enabled = bool(state_payload["auto_calibrate_enabled"])

        if (
            isinstance(episodes_payload, Mapping)
            and episodes_payload.get("episode_bank") is not None
        ):
            engine_dict["episode_bank"] = episodes_payload["episode_bank"]
        restored_engine: twin_engine.DigitalTwinEngine | None = None
        async with self._lock:
            if self.is_closed():
                return TwinRestoreResult(layer1_restored=False)
            if engine_dict:
                try:
                    loaded_engine: twin_engine.DigitalTwinEngine = (
                        await self._hass.async_add_executor_job(
                            self._restore_engine_state_sync,
                            engine_dict,
                            dict(self._flow_rates_l_min),
                            self._engine.latitude_deg,
                            self._engine.longitude_deg,
                            self._engine.pv_peak_kwp,
                            self._engine.pv_tilt_deg,
                            self._engine.pv_azimuth_deg,
                            self._engine.param_epoch,
                        )
                    )
                except Exception as err:
                    _LOGGER.warning(
                        "Failed restoring engine state; continuing with priors: %s", err
                    )
                else:
                    restored_engine = loaded_engine

            if self.is_closed():
                return TwinRestoreResult(layer1_restored=False)
            if auto_calibrate_enabled is not None:
                self._auto_calibrate_enabled = auto_calibrate_enabled
                self._has_persisted_auto_cal_pref = True
            if latest_row is not None:
                self._last_raw_row = latest_row
            if restored_engine is not None:
                self._replace_engine_locked(restored_engine)
            else:
                self._engine.update_flow_rates(self._flow_rates_l_min)
            self._clock_guard = clock.ClockJumpGuard(
                saved_wall_utc=max(saved_ts_utc, self._telemetry_store.latest_ts_utc),
                t_mono_start=time.monotonic(),
            )
        return TwinRestoreResult(layer1_restored=True)

    async def _async_apply_closed_window(
        self,
        closed: accumulator_core.WindowCloseResult,
        step_dt_s: float,
        *,
        is_summer_mode: bool,
    ) -> dict[str, float | int] | None:
        if self.is_closed():
            return None
        raw_row = closed.raw_row
        if step_dt_s > 330.0:
            raw_row["flags"] = int(raw_row["flags"]) | const.FLAG_GAP_BRIDGED
        floor_cooling_flag = bool(int(raw_row["flags"]) & const.FLAG_FLOOR_COOL)
        if is_summer_mode or floor_cooling_flag:
            raw_row["flags"] = int(raw_row["flags"]) | const.FLAG_SUMMER
        outputs = self._engine.process_5m_window(
            raw_row,
            temp_changed_wk=closed.temp_changed_wk,
            hum_changed_wk=closed.hum_changed_wk,
            stale_wk=closed.stale_wk,
            temp_changed_kt=closed.temp_changed_kt,
            hum_changed_kt=closed.hum_changed_kt,
            stale_kt=closed.stale_kt,
            dt_s=step_dt_s,
        )
        row_utils.apply_engine_outputs_to_row(raw_row, outputs, engine=self._engine)
        self._last_raw_row = raw_row
        try:
            await self._telemetry_store.async_append_row(raw_row)
        except TelemetryStorageError as err:
            _LOGGER.warning(
                "Failed persisting 5m telemetry row (ts=%d) to SQLite: %s",
                int(raw_row.get("ts_utc", 0) or 0),
                err,
            )
        return raw_row

    async def async_run_5m_tick(
        self,
        now: datetime,
        *,
        is_summer_mode: bool,
    ) -> tuple[int, dict[str, float | int]] | None:
        """Process one 5-minute window unless closing or maintenance is active."""
        if self.is_closed():
            return None
        if self._lock.locked() or self._maintenance_waiters > 0:
            _LOGGER.debug(
                "Skipping 5m tick while calibration/maintenance lock is active"
            )
            return None
        async with self._lock:
            if self.is_closed():
                return None
            self._5m_tick_done.clear()
            try:
                t_mono = time.monotonic()
                aligned_utc = round(now.timestamp() / const.DT_STEP_S) * const.DT_STEP_S
                accepted, ts_utc, dt_mono = self._clock_guard.check_and_advance(
                    aligned_utc, t_mono
                )
                if not accepted:
                    self._accumulator.close_window(ts_utc=ts_utc, t_mono=t_mono)
                    _LOGGER.warning(
                        "ClockJumpGuard skipped 5m tick (wall=%d, last=%d)",
                        ts_utc,
                        self._clock_guard.last_accepted_utc,
                    )
                    return None
                closed_window = self._accumulator.close_window(
                    ts_utc=ts_utc, t_mono=t_mono
                )
                prev_ts_utc = max(
                    self._telemetry_store.latest_ts_utc,
                    int(self._last_raw_row.get("ts_utc", 0) or 0),
                )
                if prev_ts_utc > 0 and ts_utc > prev_ts_utc:
                    elapsed_utc_s = ts_utc - prev_ts_utc
                    step_dt_s = (
                        float(const.DT_STEP_S)
                        if elapsed_utc_s <= 330
                        else float(elapsed_utc_s)
                    )
                elif dt_mono <= 330.0:
                    step_dt_s = float(const.DT_STEP_S)
                elif dt_mono <= const.MAX_RESTART_BRIDGE_GAP_S:
                    step_dt_s = float(round(dt_mono))
                else:
                    step_dt_s = dt_mono

                raw_row = await self._async_apply_closed_window(
                    closed_window, step_dt_s, is_summer_mode=is_summer_mode
                )
            finally:
                self._5m_tick_done.set()
        if raw_row is None:
            return None
        return ts_utc, raw_row

    async def async_flush(self) -> None:
        """Persist engine state and episode bank atomically (allowed when closing)."""
        last_ts_utc = max(
            self._clock_guard.last_accepted_utc, self._telemetry_store.latest_ts_utc
        )
        engine_state, episode_bank = persistence.capture_engine_snapshot(self._engine)
        await self._persistence.async_save_snapshot(
            last_ts_utc=last_ts_utc,
            auto_calibrate_enabled=self._auto_calibrate_enabled,
            engine_state=engine_state,
            episode_bank=episode_bank,
        )

    async def async_prune_old_rows(self) -> None:
        """Prune expired SQLite telemetry rows, tolerating transient lock errors."""
        try:
            await self._telemetry_store.async_prune_old_rows()
        except TelemetryStorageError as err:
            _LOGGER.warning(
                "Failed pruning old SQLite telemetry rows during 6h maintenance: %s",
                err,
            )
