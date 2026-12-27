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
from ..domain import state_codec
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
]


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
        await self.state_store.async_save(state_doc)
        if episode_bank is not None:
            await self.episode_store.async_save({"episode_bank": episode_bank})


class RuntimeStateStore:
    """Atomic Home Assistant `Store` wrapper for `RuntimePersistenceState`.

    Guarantees fail-safe recovery to
    `RuntimePersistenceState(active_control=False)` (paused) whenever the
    backing `.storage/betonbatterij.runtime_state` file is absent, unreadable,
    or malformed. The coordinator stages debounced state via `stage_dirty` and
    persists under its save lock via `async_save` / `async_flush`.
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
        self._latest_state: RuntimePersistenceState | None = None
        self._dirty: bool = False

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
        return state

    async def async_save(self, state: RuntimePersistenceState) -> None:
        """Immediately persist `state` atomically and cancel pending timers.

        Clears `_dirty` before awaiting disk I/O so a concurrent `stage_dirty`
        re-marks the store dirty, and restores `_dirty` on error or cancellation.
        """
        self._latest_state = state
        self._dirty = False
        try:
            await self._store.async_save(to_jsonable(state.to_dict()))
        except BaseException:
            self._dirty = True
            raise

    def stage_dirty(self, state: RuntimePersistenceState) -> None:
        """Stage `state` as dirty for caller-managed lock-serialized persistence."""
        self._latest_state = state
        self._dirty = True

    async def async_flush(self) -> None:
        """Immediately persist any pending debounced state (e.g. on stop)."""
        if self._dirty and self._latest_state is not None:
            await self.async_save(self._latest_state)
