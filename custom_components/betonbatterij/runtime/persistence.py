"""Home Assistant persistence lifecycle for BetonBatterij.

Encapsulates:
- Twin 3-store lifecycle behind `BetonBatterijPersistence`: state store
  (`betonbatterij.state`), episode bank store (`betonbatterij.episode_bank`),
  and the dedicated SQLite telemetry database (`/config/betonbatterij.db` via
  `HATelemetryStore`).
- Atomic runtime control store behind `RuntimeStateStore`
  (`betonbatterij.runtime_state`), failing safe to
  `RuntimePersistenceState(active_control=False)` (paused) whenever missing or
  corrupt.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from ..const import (
    RUNTIME_STORE_KEY,
    RUNTIME_STORE_VERSION,
    STORAGE_KEY_EPISODE_BANK,
    STORAGE_KEY_STATE,
    STORAGE_VERSION,
    TELEMETRY_DB_FILENAME,
)
from ..domain import primitives, state_codec
from ..domain.control import sonoff_guard
from ..domain.control_contracts import RuntimePersistenceState
from ..domain.primitives import to_jsonable
from ..telemetry.telemetry_db import HATelemetryStore, TelemetryStats

if TYPE_CHECKING:
    from ..domain.twin.engine import DigitalTwinEngine

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "BetonBatterijPersistence",
    "RuntimeStateStore",
    "capture_engine_snapshot",
    "persisted_runtime_fingerprint",
]


def persisted_runtime_fingerprint(
    state: RuntimePersistenceState,
) -> tuple[Any, ...]:
    """Return a quantized fingerprint of persisted runtime control fields."""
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


def capture_engine_snapshot(
    engine: DigitalTwinEngine,
    *,
    include_episode_bank: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Capture `(engine_state_dict, episode_bank)` atomically from `engine`."""
    engine_state = dict(engine.to_state_dict(include_episode_bank=include_episode_bank))
    if not include_episode_bank:
        return engine_state, None
    episode_bank: dict[str, Any] | None = engine_state.pop("episode_bank", None)
    if episode_bank is None:
        episode_bank = engine.episode_bank.to_dict()
    return engine_state, episode_bank


class BetonBatterijPersistence:
    """Manage loading and atomic saving across the 3 BetonBatterij HA stores.

    Attributes:
        telemetry_store: Executor-offloaded SQLite telemetry store
            (`/config/betonbatterij.db`).
        state_store: Engine parameters, Kalman states, and preferences store.
        episode_store: Dedicated store for the episode bank payload.
    """

    def __init__(self, hass: HomeAssistant) -> None:
        """Initialize the SQLite telemetry, state, and episode-bank stores."""
        db_path = Path(hass.config.path(TELEMETRY_DB_FILENAME))
        self.telemetry_store: HATelemetryStore = HATelemetryStore(hass, db_path)
        self.state_store: Store[dict[str, Any]] = Store(
            hass,
            STORAGE_VERSION,
            STORAGE_KEY_STATE,
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        self.episode_store: Store[dict[str, Any]] = Store(
            hass,
            STORAGE_VERSION,
            STORAGE_KEY_EPISODE_BANK,
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        self._save_lock = asyncio.Lock()

    async def async_load_all(
        self,
    ) -> tuple[
        Mapping[str, Any] | None,
        Mapping[str, Any] | None,
        TelemetryStats,
        dict[str, float | int] | None,
    ]:
        """Load state, episode bank, and initialize the SQLite telemetry store.

        Returns:
            Tuple `(state_payload, episode_payload, telemetry_stats, latest_row)`.
        """
        state_payload, episode_payload, (stats, latest_row) = await asyncio.gather(
            self.state_store.async_load(),
            self.episode_store.async_load(),
            self.telemetry_store.async_initialize(),
        )
        return state_payload, episode_payload, stats, latest_row

    async def async_save_snapshot(
        self,
        *,
        last_ts_utc: int,
        auto_calibrate_enabled: bool,
        engine_state: Mapping[str, Any],
        episode_bank: Any = None,
    ) -> None:
        """Persist a pre-captured atomic twin engine & episode snapshot."""
        state_doc: dict[str, Any] = {
            "last_ts_utc": last_ts_utc,
            "auto_calibrate_enabled": auto_calibrate_enabled,
            "engine": dict(engine_state),
        }
        async with self._save_lock:
            await self.state_store.async_save(state_doc)
            if episode_bank is not None:
                await self.episode_store.async_save({"episode_bank": episode_bank})


class RuntimeStateStore:
    """Atomic Home Assistant `Store` wrapper for `RuntimePersistenceState`.

    Guarantees fail-safe recovery to
    `RuntimePersistenceState(active_control=False)` (paused) whenever the
    backing `.storage/betonbatterij.runtime_state` file is absent, unreadable,
    or malformed. Owns a private `_save_lock`, dirty-fingerprint tracking, and
    coalesced persistence (`stage_if_dirty`, `async_persist`,
    `async_shutdown_flush`).
    """

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        key: str = RUNTIME_STORE_KEY,
        version: int = RUNTIME_STORE_VERSION,
    ) -> None:
        """Initialize the atomic store for runtime control state."""
        self._store: Store[dict[str, Any]] = Store(
            hass,
            version,
            key,
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        self._save_lock = asyncio.Lock()
        self._latest_state: RuntimePersistenceState | None = None
        self._dirty: bool = False
        self._inflight_fp: tuple[Any, ...] | None = None
        self._last_persisted_fp: tuple[Any, ...] = persisted_runtime_fingerprint(
            RuntimePersistenceState(active_control=False)
        )

    @property
    def store(self) -> Store[dict[str, Any]]:
        """Underlying Home Assistant `Store` instance."""
        return self._store

    @property
    def is_dirty(self) -> bool:
        """True when a scheduled debounced save has not yet been persisted."""
        return self._dirty

    @property
    def latest_state(self) -> RuntimePersistenceState | None:
        """Most recently loaded or staged `RuntimePersistenceState`."""
        return self._latest_state

    async def async_load(self) -> RuntimePersistenceState:
        """Load persisted runtime state, failing safe to `active_control=False`."""
        try:
            raw = await self._store.async_load()
        except Exception as err:
            _LOGGER.warning(
                "Failed to load %s store (%s); starting fail-safe paused "
                "(active_control=False)",
                RUNTIME_STORE_KEY,
                err,
            )
            state = RuntimePersistenceState(active_control=False)
            self._latest_state = state
            self._dirty = False
            self._last_persisted_fp = persisted_runtime_fingerprint(state)
            return state

        if not isinstance(raw, Mapping):
            if raw is not None:
                _LOGGER.warning(
                    "Corrupt non-mapping payload in %s (%s); starting "
                    "fail-safe paused (active_control=False)",
                    RUNTIME_STORE_KEY,
                    type(raw).__name__,
                )
            state = RuntimePersistenceState(active_control=False)
            self._latest_state = state
            self._dirty = False
            self._last_persisted_fp = persisted_runtime_fingerprint(state)
            return state

        try:
            state = state_codec.decode_runtime_state(raw)
        except Exception as err:
            _LOGGER.warning(
                "Failed to parse %s payload (%s); starting fail-safe paused "
                "(active_control=False)",
                RUNTIME_STORE_KEY,
                err,
            )
            state = RuntimePersistenceState(active_control=False)

        self._latest_state = state
        self._dirty = False
        self._last_persisted_fp = persisted_runtime_fingerprint(state)
        return state

    async def _async_save_unlocked(self, state: RuntimePersistenceState) -> None:
        """Persist `state` atomically; caller must hold `_save_lock`."""
        self._latest_state = state
        self._dirty = False
        state_fp = persisted_runtime_fingerprint(state)
        self._inflight_fp = state_fp
        try:
            await self._store.async_save(to_jsonable(state.to_dict()))
        except BaseException:
            self._dirty = True
            raise
        finally:
            self._inflight_fp = None
        self._last_persisted_fp = state_fp

    def stage_if_dirty(self, state: RuntimePersistenceState) -> bool:
        """Stage `state` as dirty when its persisted fingerprint changed."""
        reference_fp = (
            self._inflight_fp
            if self._inflight_fp is not None
            else self._last_persisted_fp
        )
        if not self._dirty and persisted_runtime_fingerprint(state) == reference_fp:
            return False
        self._latest_state = state
        self._dirty = True
        return True

    async def async_persist(self, state: RuntimePersistenceState) -> None:
        """Persist `state` (and any newer staged state) under `_save_lock`."""
        if state is not self._latest_state:
            self._latest_state = state
            self._dirty = True
        async with self._save_lock:
            while self._dirty and self._latest_state is not None:
                target = self._latest_state
                await self._async_save_unlocked(target)
                if self._latest_state is target:
                    return

    async def async_shutdown_flush(self, final_state: RuntimePersistenceState) -> None:
        """Persist `final_state` on shutdown only if dirty or changed."""
        async with self._save_lock:
            if self._dirty or self._latest_state != final_state:
                await self._async_save_unlocked(final_state)
