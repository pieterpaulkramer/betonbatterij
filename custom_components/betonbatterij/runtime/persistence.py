"""Home Assistant persistence lifecycle for BetonBatterij.

Encapsulates:
- Twin 3-store lifecycle behind `BetonBatterijPersistence`: state store
  (`betonbatterij.state`), lazily accessed episode bank store
  (`betonbatterij.episode_bank`), and the dedicated SQLite telemetry database
  (`/config/betonbatterij.db` via `HATelemetryStore`).
- Atomic runtime control store behind `RuntimeStateStore`
  (`betonbatterij.runtime_state`), failing safe to
  `RuntimePersistenceState(active_control=False)` (paused) whenever missing or
  corrupt.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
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
from ..telemetry.telemetry_db import HATelemetryStore

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "BetonBatterijPersistence",
    "EpisodeBankLoadResult",
    "Layer1LoadedData",
    "RuntimeStateStore",
    "persisted_runtime_fingerprint",
]


@dataclass(frozen=True, slots=True)
class EpisodeBankLoadResult:
    """Typed status and optional payload from loading `betonbatterij.episode_bank`."""

    status: Literal["loaded", "missing", "io_error", "corrupt"]
    data: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Layer1LoadedData:
    """Loaded Layer-1 state store payload and latest telemetry row."""

    state_payload: Mapping[str, Any] | None
    latest_row: dict[str, float | int] | None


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


class BetonBatterijPersistence:
    """Manage loading and atomic saving across the 3 BetonBatterij HA stores.

    `state_store` and `telemetry_store` are opened and loaded eagerly at
    startup; `episode_store` is loaded and saved lazily during calibration and
    telemetry snapshots.

    Attributes:
        telemetry_store: Executor-offloaded SQLite telemetry store
            (`/config/betonbatterij.db`).
        state_store: Engine parameters, Kalman states, and preferences store.
        episode_store: Dedicated store for the lazily accessed episode bank.
    """

    def __init__(
        self,
        telemetry_store: HATelemetryStore,
        state_store: Store[dict[str, Any]],
        episode_store: Store[dict[str, Any]],
    ) -> None:
        """Bind already-opened telemetry, state, and episode-bank stores."""
        self.telemetry_store: HATelemetryStore = telemetry_store
        self.state_store: Store[dict[str, Any]] = state_store
        self.episode_store: Store[dict[str, Any]] = episode_store
        self._save_lock = asyncio.Lock()

    @classmethod
    async def async_open_and_load(
        cls,
        hass: HomeAssistant,
    ) -> tuple[BetonBatterijPersistence, Layer1LoadedData]:
        """Open Layer-1 stores and eagerly load state and telemetry only."""
        state_store: Store[dict[str, Any]] = Store(
            hass,
            STORAGE_VERSION,
            STORAGE_KEY_STATE,
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        episode_store: Store[dict[str, Any]] = Store(
            hass,
            STORAGE_VERSION,
            STORAGE_KEY_EPISODE_BANK,
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        db_path = Path(hass.config.path(TELEMETRY_DB_FILENAME))
        state_payload, (telemetry_store, latest_row) = await asyncio.gather(
            state_store.async_load(),
            HATelemetryStore.async_open(hass, db_path),
        )
        loaded = Layer1LoadedData(
            state_payload=state_payload,
            latest_row=latest_row,
        )
        return cls(telemetry_store, state_store, episode_store), loaded

    async def async_save_twin_state(
        self,
        *,
        last_ts_utc: int,
        auto_calibrate_enabled: bool,
        engine_state: Mapping[str, Any],
    ) -> None:
        """Persist twin engine state atomically under `_save_lock`."""
        state_doc: dict[str, Any] = {
            "last_ts_utc": last_ts_utc,
            "auto_calibrate_enabled": auto_calibrate_enabled,
            "engine": dict(engine_state),
        }
        async with self._save_lock:
            await self.state_store.async_save(state_doc)

    async def async_load_episode_bank(self) -> EpisodeBankLoadResult:
        """Lazily load the persisted episode bank with explicit failure status."""
        try:
            payload = await self.episode_store.async_load()
        except (HomeAssistantError, OSError) as err:
            if isinstance(err, HomeAssistantError) and isinstance(
                err.__cause__, ValueError
            ):
                _LOGGER.warning(
                    "Failed to parse %s store (%s); ignoring persisted episode bank",
                    self.episode_store.key,
                    err,
                )
                return EpisodeBankLoadResult(status="corrupt")
            _LOGGER.warning(
                "Failed to load %s store (%s); continuing without persisted "
                "episode bank",
                self.episode_store.key,
                err,
            )
            return EpisodeBankLoadResult(status="io_error")
        except (ValueError, TypeError) as err:
            _LOGGER.warning(
                "Failed to parse %s store (%s); ignoring persisted episode bank",
                self.episode_store.key,
                err,
            )
            return EpisodeBankLoadResult(status="corrupt")
        if payload is None:
            return EpisodeBankLoadResult(status="missing")
        if isinstance(payload, Mapping):
            raw = payload.get("episode_bank")
            if raw is None:
                return EpisodeBankLoadResult(status="missing")
            if isinstance(raw, Mapping):
                return EpisodeBankLoadResult(status="loaded", data=dict(raw))
            _LOGGER.warning(
                "Corrupt episode_bank field in %s (%s); ignoring persisted bank",
                self.episode_store.key,
                type(raw).__name__,
            )
            return EpisodeBankLoadResult(status="corrupt")
        _LOGGER.warning(
            "Corrupt non-mapping payload in %s (%s); ignoring persisted bank",
            self.episode_store.key,
            type(payload).__name__,
        )
        return EpisodeBankLoadResult(status="corrupt")

    async def async_save_episode_bank(self, episode_bank: Mapping[str, Any]) -> None:
        """Persist the episode bank mapping atomically under `_save_lock`."""
        async with self._save_lock:
            await self.episode_store.async_save({"episode_bank": dict(episode_bank)})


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
        store: Store[dict[str, Any]],
        initial_state: RuntimePersistenceState,
    ) -> None:
        """Bind an atomic store and its already-loaded initial state."""
        self._store: Store[dict[str, Any]] = store
        self._save_lock = asyncio.Lock()
        self._latest_state: RuntimePersistenceState = initial_state
        self._dirty: bool = False
        self._inflight_fp: tuple[Any, ...] | None = None
        self._last_persisted_fp: tuple[Any, ...] = persisted_runtime_fingerprint(
            initial_state
        )

    @classmethod
    async def async_open(
        cls,
        hass: HomeAssistant,
    ) -> tuple[RuntimeStateStore, RuntimePersistenceState]:
        """Load persisted runtime state, failing safe to `active_control=False`."""
        store: Store[dict[str, Any]] = Store(
            hass,
            RUNTIME_STORE_VERSION,
            RUNTIME_STORE_KEY,
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        state = RuntimePersistenceState(active_control=False)
        try:
            raw = await store.async_load()
        except Exception as err:
            _LOGGER.warning(
                "Failed to load %s store (%s); starting fail-safe paused "
                "(active_control=False)",
                store.key,
                err,
            )
        else:
            if not isinstance(raw, Mapping):
                if raw is not None:
                    _LOGGER.warning(
                        "Corrupt non-mapping payload in %s (%s); starting "
                        "fail-safe paused (active_control=False)",
                        store.key,
                        type(raw).__name__,
                    )
            else:
                try:
                    state = state_codec.decode_runtime_state(raw)
                except Exception as err:
                    _LOGGER.warning(
                        "Failed to parse %s payload (%s); starting fail-safe paused "
                        "(active_control=False)",
                        store.key,
                        err,
                    )
        return cls(store, state), state

    @property
    def store(self) -> Store[dict[str, Any]]:
        """Underlying Home Assistant `Store` instance."""
        return self._store

    @property
    def is_dirty(self) -> bool:
        """True when a scheduled debounced save has not yet been persisted."""
        return self._dirty

    @property
    def latest_state(self) -> RuntimePersistenceState:
        """Most recently loaded or staged `RuntimePersistenceState`."""
        return self._latest_state

    async def _async_save_unlocked(self, state: RuntimePersistenceState) -> None:
        """Persist `state` atomically; caller must hold `_save_lock`."""
        self._latest_state = state
        self._dirty = False
        state_fp = persisted_runtime_fingerprint(state)
        self._inflight_fp = state_fp
        try:
            await self._store.async_save(to_jsonable(state))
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
            while self._dirty:
                target = self._latest_state
                await self._async_save_unlocked(target)
                if self._latest_state is target:
                    return

    async def async_shutdown_flush(self, final_state: RuntimePersistenceState) -> None:
        """Persist `final_state` on shutdown only if dirty or changed."""
        async with self._save_lock:
            if self._dirty or self._latest_state != final_state:
                await self._async_save_unlocked(final_state)
