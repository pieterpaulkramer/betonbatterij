"""Home Assistant event-bus adapter around `WindowAccumulatorCore`.

Subscribes to Home Assistant state-change events for all watched entities and
delegates pure sub-5-minute integration and row assembly to `accumulator_core.py`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from ..house_config import (
    HOUSE_ENTITIES,
    ROOM_SENSORS,
    HouseEntityConfig,
    RoomSensorConfig,
)
from .accumulator_core import (
    WindowAccumulatorCore,
    WindowCloseResult,
    collect_watched_entity_ids,
)

if TYPE_CHECKING:
    from homeassistant.core import Event, HomeAssistant, State

__all__ = [
    "HAWindowAccumulator",
    "collect_watched_entity_ids",
]


def _dt_to_utc_ts(dt_val: datetime | None) -> float | None:
    if dt_val is None:
        return None
    if dt_val.tzinfo is None:
        return dt_val.replace(tzinfo=UTC).timestamp()
    return dt_val.timestamp()


class HAWindowAccumulator:
    """Home Assistant event-bus adapter around `WindowAccumulatorCore`."""

    def __init__(
        self,
        hass: HomeAssistant,
        entities: HouseEntityConfig = HOUSE_ENTITIES,
        room_sensors: Mapping[str, RoomSensorConfig] = ROOM_SENSORS,
    ) -> None:
        """Initialize the adapter lazily without pre-allocating a throwaway core."""
        self._hass = hass
        self._entities = entities
        self._room_sensors = dict(room_sensors)
        self._core: WindowAccumulatorCore | None = None
        self._unsub: Callable[[], None] | None = None

    @property
    def core(self) -> WindowAccumulatorCore:
        """Return the active pure-Python accumulator core, allocating on demand."""
        if self._core is None:
            self._core = WindowAccumulatorCore(
                t_mono=time.monotonic(),
                entities=self._entities,
                room_sensors=self._room_sensors,
            )
        return self._core

    def configure(
        self,
        entities: HouseEntityConfig,
        room_sensors: Mapping[str, RoomSensorConfig],
    ) -> None:
        """Apply loaded entity and room-sensor mappings prior to `start()`."""
        self._entities = entities
        self._room_sensors = dict(room_sensors)
        self._core = None

    def start(self) -> None:
        """Seed current Home Assistant states and subscribe to state events."""
        from homeassistant.core import callback
        from homeassistant.helpers.event import async_track_state_change_event

        self.stop()
        t_now = time.monotonic()
        self._core = WindowAccumulatorCore(
            t_mono=t_now,
            entities=self._entities,
            room_sensors=self._room_sensors,
        )
        watched = self._core.watched_entity_ids()
        for entity_id in watched:
            state = self._hass.states.get(entity_id)
            if state is not None:
                self._ingest_ha_state(state, t_now, is_initial_seed=True)

        @callback
        def _on_state_event(event: Event) -> None:
            new_state: State | None = event.data.get("new_state")
            if new_state is None:
                return
            self._ingest_ha_state(new_state, time.monotonic(), is_initial_seed=False)

        self._unsub = async_track_state_change_event(
            self._hass, watched, _on_state_event
        )

    def stop(self) -> None:
        """Unsubscribe from Home Assistant state change events."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def _ingest_ha_state(
        self, state: State, t_mono: float, *, is_initial_seed: bool
    ) -> None:
        last_changed = _dt_to_utc_ts(state.last_changed)
        last_reported = _dt_to_utc_ts(state.last_reported) or last_changed
        self.core.ingest_state(
            entity_id=state.entity_id,
            state_str=state.state,
            attributes=state.attributes,
            t_mono=t_mono,
            last_changed_utc=last_changed,
            last_reported_utc=last_reported,
            is_initial_seed=is_initial_seed,
        )

    def close_window(
        self,
        ts_utc: int,
        t_mono: float | None = None,
        window_dt: float | None = None,
    ) -> WindowCloseResult:
        """Close the active 5-minute window and return `WindowCloseResult`."""
        mono = time.monotonic() if t_mono is None else float(t_mono)
        return self.core.close_window(ts_utc=ts_utc, t_mono=mono, window_dt=window_dt)
