"""Home Assistant persistence lifecycle for BetonBatterij (Layer 1 & Layer 2a).

Encapsulates:
- Layer 1 3-store lifecycle behind `BetonBatterijPersistence`: state store
  (`betonbatterij.state`), episode bank store (`betonbatterij.episode_bank`),
  and 14-chunk rotating ringbuffer store (`betonbatterij.ringbuffer_w00..13`).
- Layer 2a atomic runtime state store behind `RuntimeStateStore`
  (`betonbatterij.runtime_state`, schema v2) with automatic v1 -> v2 schema
  migration, failing safe to `RuntimePersistenceState(active_control=False)`
  (paused) whenever missing or corrupt.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from ..const import (
    RUNTIME_STORE_KEY,
    RUNTIME_STORE_VERSION,
    STORAGE_KEY_EPISODE_BANK,
    STORAGE_KEY_STATE,
    STORAGE_VERSION,
)
from ..domain.layer2_contracts import (
    DhwRuntimeState,
    ExecutionPersistenceState,
    ModeState,
    OverrideState,
    RuntimePersistenceState,
)
from ..domain.time_utils import to_jsonable
from ._ha_compat import HomeAssistant, Store
from .storage_ring import ColumnarRingBuffer, HARingBufferStore

_LOGGER = logging.getLogger(__name__)

_V1_SECTION_FIELDS: Mapping[str, tuple[str, ...]] = {
    "mode": tuple(f.name for f in fields(ModeState)),
    "overrides": tuple(f.name for f in fields(OverrideState)),
    "dhw": tuple(f.name for f in fields(DhwRuntimeState)),
    "execution": tuple(f.name for f in fields(ExecutionPersistenceState)),
}
_V1_HYBRID_FIELD_MAP: Mapping[str, str] = {
    "mode": "hybrid_office_mode",
    "ac_last_switch_utc": "hybrid_ac_last_switch_utc",
    "last_fan_mode": "hybrid_last_fan_mode",
    "manual_override_until_utc": "mhi_override_until_utc",
}

__all__ = [
    "BetonBatterijPersistence",
    "RuntimeStateStore",
    "capture_engine_snapshot",
]


def capture_engine_snapshot(engine: Any) -> tuple[dict[str, Any], Any]:
    """Capture `(engine_state_dict, episode_bank)` atomically from `engine`."""
    engine_dict = dict(engine.to_state_dict())
    episode_bank = engine_dict.pop("episode_bank", None)
    if episode_bank is None and hasattr(engine, "episode_bank"):
        eb_attr = engine.episode_bank
        if hasattr(eb_attr, "to_dict"):
            episode_bank = eb_attr.to_dict()
        elif isinstance(eb_attr, (dict, list)):
            episode_bank = eb_attr
    return engine_dict, episode_bank


class BetonBatterijPersistence:
    """Manage loading and atomic saving across the 3 BetonBatterij HA stores.

    Attributes:
        ringbuffer: In-memory 90-day columnar ring buffer.
        ring_store: Weekly chunk `HARingBufferStore`.
        state_store: Engine parameters, Kalman states, and preferences store.
        episode_store: Dedicated store for the episode bank payload.
    """

    def __init__(self, hass: HomeAssistant, ringbuffer: ColumnarRingBuffer) -> None:
        """Initialize the ringbuffer, state, and episode-bank stores."""
        self.ringbuffer = ringbuffer
        self.ring_store: HARingBufferStore = HARingBufferStore(hass, ringbuffer)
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
    ) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, int]:
        """Load state, episode bank, and all 14 weekly ringbuffer chunks.

        Returns:
            Tuple `(state_payload, episode_payload, ringbuffer_row_count)`.
        """
        state_payload = await self.state_store.async_load()
        episode_payload = await self.episode_store.async_load()
        row_count = await self.ring_store.async_load_all()
        return state_payload, episode_payload, row_count

    async def async_save_snapshot(
        self,
        *,
        last_ts_utc: int,
        auto_calibrate_enabled: bool,
        engine_state: Mapping[str, Any],
        episode_bank: Any = None,
    ) -> None:
        """Persist a pre-captured atomic Layer 1 engine & episode snapshot."""
        state_doc: dict[str, Any] = {
            "last_ts_utc": int(last_ts_utc),
            "auto_calibrate_enabled": bool(auto_calibrate_enabled),
            "engine": dict(engine_state),
        }
        await self.state_store.async_save(state_doc)
        if episode_bank is not None:
            await self.episode_store.async_save({"episode_bank": episode_bank})

    async def async_save_state_and_episodes(
        self,
        engine: Any,
        *,
        last_ts_utc: int,
        auto_calibrate_enabled: bool,
    ) -> None:
        """Persist engine state, preferences, and optional episode bank."""
        engine_dict, episode_bank = capture_engine_snapshot(engine)
        await self.async_save_snapshot(
            last_ts_utc=last_ts_utc,
            auto_calibrate_enabled=auto_calibrate_enabled,
            engine_state=engine_dict,
            episode_bank=episode_bank,
        )

    async def async_flush_all(
        self,
        engine: Any,
        *,
        last_ts_utc: int,
        auto_calibrate_enabled: bool,
    ) -> None:
        """Persist dirty weekly ringbuffer chunks, engine state, and episodes."""
        engine_dict, episode_bank = capture_engine_snapshot(engine)
        await self.ring_store.async_save_dirty()
        await self.async_save_snapshot(
            last_ts_utc=last_ts_utc,
            auto_calibrate_enabled=auto_calibrate_enabled,
            engine_state=engine_dict,
            episode_bank=episode_bank,
        )


def _migrate_v1_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Map legacy Store v1 flat fields into the nested v2 runtime schema."""
    migrated: dict[str, Any] = dict(raw)
    for section, field_names in _V1_SECTION_FIELDS.items():
        existing = migrated.get(section)
        sec_map = dict(existing) if isinstance(existing, Mapping) else {}
        for fname in field_names:
            if fname not in sec_map and fname in raw:
                sec_map[fname] = raw[fname]
        if sec_map:
            migrated[section] = sec_map

    if isinstance(legacy_ho := raw.get("hybrid_office_state"), Mapping):
        ov_map = (
            dict(migrated["overrides"])
            if isinstance(migrated.get("overrides"), Mapping)
            else {}
        )
        for old_k, new_k in _V1_HYBRID_FIELD_MAP.items():
            if new_k not in ov_map and old_k in legacy_ho:
                ov_map[new_k] = legacy_ho[old_k]
        migrated["overrides"] = ov_map

    if not isinstance(migrated.get("kpi"), Mapping) and isinstance(
        legacy_kpi := raw.get("kpi_state"), Mapping
    ):
        migrated["kpi"] = (
            dict(legacy_kpi) if "today" in legacy_kpi else {"today": dict(legacy_kpi)}
        )

    migrated["schema_version"] = RUNTIME_STORE_VERSION
    return migrated


class _MigratingRuntimeStore(Store[dict[str, Any]]):
    """Home Assistant `Store` subclass implementing v1 -> v2 schema migration."""

    async def _async_migrate_func(
        self,
        old_major_version: int,
        old_minor_version: int,
        old_data: Any,
    ) -> dict[str, Any]:
        """Migrate older runtime store payloads to the current v2 schema.

        Preserves all valid fields (mapping flat v1 fields into the 5-part
        `RuntimePersistenceState` structure) so a schema bump never silently
        wipes persisted state back to empty defaults.
        """
        _LOGGER.info(
            "Migrating %s store from v%s.%s to v%s.%s",
            self.key,
            old_major_version,
            old_minor_version,
            self.version,
            self.minor_version,
        )
        if not isinstance(old_data, Mapping):
            return to_jsonable(RuntimePersistenceState(active_control=False).to_dict())
        migrated = RuntimePersistenceState.from_dict(_migrate_v1_payload(old_data))
        return to_jsonable(migrated.to_dict())


class RuntimeStateStore:
    """Atomic Home Assistant `Store` v2 wrapper for `RuntimePersistenceState`.

    Guarantees fail-safe recovery to
    `RuntimePersistenceState(active_control=False)` (paused) whenever the
    backing `.storage/betonbatterij.runtime_state` file is absent, unreadable,
    or malformed. Regular updates can be coalesced with
    `schedule_save(state, delay_s=30.0)` and flushed atomically on critical
    events or shutdown via `async_save` / `async_flush`.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        key: str = RUNTIME_STORE_KEY,
        version: int = RUNTIME_STORE_VERSION,
    ) -> None:
        """Initialize the migrating atomic Store v2 for Layer 2a runtime state."""
        self._store: Store[dict[str, Any]] = _MigratingRuntimeStore(
            hass,
            int(version),
            str(key),
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        self._latest_state: RuntimePersistenceState | None = None
        self._dirty: bool = False

    @property
    def store(self) -> Store[dict[str, Any]]:
        """Underlying migrating Home Assistant `Store` instance."""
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
            state = RuntimePersistenceState.from_dict(raw)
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

        Clears `_dirty` before awaiting disk I/O so a concurrent `schedule_save`
        re-marks the store dirty, and restores `_dirty` on error or cancellation.
        """
        self._latest_state = state
        self._dirty = False
        try:
            await self._store.async_save(to_jsonable(state.to_dict()))
        except BaseException:
            self._dirty = True
            raise

    def _serialize_latest(self) -> dict[str, Any]:
        """Data callback invoked by `Store.async_delay_save`."""
        self._dirty = False
        state = (
            self._latest_state
            if self._latest_state is not None
            else RuntimePersistenceState(active_control=False)
        )
        return to_jsonable(state.to_dict())

    def schedule_save(
        self,
        state: RuntimePersistenceState,
        delay_s: float = 30.0,
    ) -> None:
        """Stage `state` for debounced persistence via `Store.async_delay_save`."""
        self._latest_state = state
        self._dirty = True
        self._store.async_delay_save(
            self._serialize_latest,
            max(0.0, float(delay_s)),
        )

    async def async_flush(self) -> None:
        """Immediately persist any pending debounced state (e.g. on stop)."""
        if self._dirty and self._latest_state is not None:
            await self.async_save(self._latest_state)
