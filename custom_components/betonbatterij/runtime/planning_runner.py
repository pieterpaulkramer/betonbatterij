"""Callback-free Timescale-3 receding-horizon planning runner.

Encapsulates the planning lock, forecast fetching, executor-offloaded planning
pipeline execution, optimistic input versioning, stale forecast-cache
reconciliation, lockout recovery replan detection, and last-plan state behind
`async with runner.session() as run_plan:`. Timers, background-task spawning,
Home Assistant boot checks, and coordinator snapshot notifications remain on
`BetonBatterijCoordinator`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Protocol

from homeassistant.core import HomeAssistant

from .. import house_config
from ..domain import contracts, primitives
from ..domain.control import execution_pipeline
from ..domain.control_contracts import (
    CANONICAL_ZONE_KEYS,
    ControlIntent,
    DayPlan,
    DhwPlan,
    ForecastCacheSnapshot,
    HorizonForecast,
    OptimizationGoal,
    PrimaryActivity,
    RuntimePersistenceState,
    UserPlannerOptions,
    ValveIntentKind,
    default_zone_profiles,
)
from ..domain.physics import building
from ..domain.planner import planning_pipeline
from . import forecast_fetcher, ha_reader, watchdog

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "PlanCommitDelta",
    "PlanSessionRun",
    "PlanningContext",
    "PlanningRunner",
]


def _collect_schedule_entity_ids(options: UserPlannerOptions) -> tuple[str, ...]:
    """Return sorted unique Home Assistant schedule entity IDs from `options`."""
    default_profiles = default_zone_profiles()
    unique_ids: set[str] = set()
    for zone_key in CANONICAL_ZONE_KEYS:
        profile = options.zone_profiles.get(zone_key, default_profiles[zone_key])
        if profile.schedule_entity_id:
            unique_ids.add(profile.schedule_entity_id)
    return tuple(sorted(unique_ids))


@dataclass(frozen=True, slots=True)
class PlanningContext:
    """Immutable per-tick input captured inside `PlanningRunner.session()`."""

    now_utc: int
    twin_snap: contracts.ThermalTwinProtocol
    runtime_snapshot: RuntimePersistenceState
    options_snapshot: UserPlannerOptions
    bundle: ha_reader.LiveTelemetryBundle
    hp_primary_activity: PrimaryActivity
    buffer_offsets: contracts.BufferSensorOffsets


@dataclass(frozen=True, slots=True)
class PlanCommitDelta:
    """Result returned from a `PlanningRunner.session()` run for coordinator commit."""

    plan_output: planning_pipeline.PlanningPipelineOutput | None
    refreshed_cache: ForecastCacheSnapshot | None
    runtime_snapshot: RuntimePersistenceState
    captured_epoch: int
    stale_only: bool


class PlanSessionRun(Protocol):
    """Scoped async callable yielded by `PlanningRunner.session()`."""

    def __call__(
        self,
        ctx: PlanningContext,
        *,
        bypass_hysteresis: bool = False,
    ) -> Awaitable[PlanCommitDelta | None]:
        """Execute forecast refresh and planning pipeline under the held lock."""


class PlanningRunner:
    """Owns Timescale-3 planning lock, versioning, forecasts, and plan outputs.

    The private `_lock` serializes receding-horizon planning cycles without
    holding any coordinator callbacks or exposing the raw lock instance.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        entities: house_config.HouseEntityConfig,
        *,
        tz_name: str,
        lat_deg: float | None,
        lon_deg: float | None,
        jeroen_api_key: str | None,
    ) -> None:
        """Initialize the forecast fetcher, private lock, and empty plan state."""
        self._hass = hass
        self._tz_name = tz_name
        ha_config = hass.config
        config_lat = primitives.parse_finite_float(ha_config.latitude)
        config_lon = primitives.parse_finite_float(ha_config.longitude)
        if lat_deg is not None:
            self._lat_deg: float = float(lat_deg)
        elif config_lat is not None:
            self._lat_deg = config_lat
        else:
            self._lat_deg = building.LATITUDE_DEG

        if lon_deg is not None:
            self._lon_deg: float = float(lon_deg)
        elif config_lon is not None:
            self._lon_deg = config_lon
        else:
            self._lon_deg = building.LONGITUDE_DEG

        self.forecast_fetcher = forecast_fetcher.ForecastFetcher(
            hass,
            entities,
            tz_name=tz_name,
            jeroen_api_key=jeroen_api_key,
        )
        self.last_plan: planning_pipeline.PlanningPipelineOutput | None = None
        self.last_horizon: HorizonForecast | None = None
        self.last_day_plan: DayPlan | None = None
        self.last_dhw_plan: DhwPlan | None = None
        self.last_control_intent: ControlIntent | None = None

        self._lock = asyncio.Lock()
        self._closed: bool = False
        self._input_version: int = 0
        self._jeroen_key_generation: int = 0
        self._lockout_replan_for_intent: ControlIntent | None = None

    @property
    def is_running(self) -> bool:
        """Return True while a planning session holds the private lock."""
        return self._lock.locked()

    def is_closed(self) -> bool:
        """Return True once `close()` has marked this runner closed."""
        return self._closed

    @property
    def input_version(self) -> int:
        """Return the current optimistic planning input version counter."""
        return self._input_version

    def invalidate_inputs(self) -> None:
        """Bump input version so any in-flight plan discards stale outputs."""
        self._input_version += 1

    def set_entities(self, entities: house_config.HouseEntityConfig) -> None:
        """Update Home Assistant entity IDs used by the forecast fetcher."""
        self.forecast_fetcher.entities = entities

    def set_jeroen_api_key(self, api_key: str | None) -> bool:
        """Update optional Jeroen.nl API key and advance generation if changed."""
        key_changed = self.forecast_fetcher.set_jeroen_api_key(api_key)
        if key_changed:
            self._jeroen_key_generation += 1
        return key_changed

    def maybe_schedule_lockout_replan(
        self,
        watchdog_result: watchdog.WatchdogCheckResult,
        bundle: ha_reader.LiveTelemetryBundle,
    ) -> bool:
        """Return True once when zones recover from `STALE_LOCKOUT`."""
        intent = self.last_control_intent
        if intent is None or self._lockout_replan_for_intent is intent:
            return False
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
            return False
        self._lockout_replan_for_intent = intent
        _LOGGER.info(
            "Zone(s) %s recovered from stale lockout; scheduling immediate replan",
            ", ".join(sorted(zone_key.value for zone_key in recovered_zones)),
        )
        return True

    def clear_lockout_replan(self) -> None:
        """Reset lockout recovery deduplication marker so retries can fire."""
        self._lockout_replan_for_intent = None

    def close(self) -> None:
        """Mark runner closed so uncancelled planning calls abort cleanly."""
        self._closed = True
        self._lockout_replan_for_intent = None

    @asynccontextmanager
    async def session(self) -> AsyncIterator[PlanSessionRun]:
        """Acquire the planning lock and yield a scoped planning runner."""
        async with self._lock:
            active = True

            async def _run(
                ctx: PlanningContext,
                *,
                bypass_hysteresis: bool = False,
            ) -> PlanCommitDelta | None:
                if not active:
                    raise RuntimeError("Planning session is no longer active")
                return await self._async_run_locked(
                    ctx,
                    bypass_hysteresis=bypass_hysteresis,
                )

            try:
                yield _run
            except BaseException:
                self._lockout_replan_for_intent = None
                raise
            finally:
                active = False

    def _reconcile_stale_forecast_cache(
        self,
        refreshed_cache: ForecastCacheSnapshot | None,
        *,
        jeroen_key_gen_snap: int,
    ) -> ForecastCacheSnapshot | None:
        """Keep fresh cache data on stale ticks without reviving cleared API keys."""
        if refreshed_cache is None:
            return None
        if not self.forecast_fetcher.has_jeroen_api_key:
            return replace(
                refreshed_cache,
                price_forecast_eur_kwh={},
                price_forecast_fetched_utc=None,
                price_forecast_rate_limit_reset_utc=None,
            )
        if (
            self._jeroen_key_generation != jeroen_key_gen_snap
            and refreshed_cache.price_forecast_rate_limit_reset_utc is not None
        ):
            return replace(
                refreshed_cache,
                price_forecast_rate_limit_reset_utc=None,
            )
        return refreshed_cache

    def _stale_delta(
        self,
        refreshed_cache: ForecastCacheSnapshot | None,
        *,
        jeroen_key_gen_snap: int,
        runtime_snapshot: RuntimePersistenceState,
        captured_epoch: int,
    ) -> PlanCommitDelta:
        return PlanCommitDelta(
            plan_output=None,
            refreshed_cache=self._reconcile_stale_forecast_cache(
                refreshed_cache, jeroen_key_gen_snap=jeroen_key_gen_snap
            ),
            runtime_snapshot=runtime_snapshot,
            captured_epoch=captured_epoch,
            stale_only=True,
        )

    async def _async_run_locked(
        self,
        ctx: PlanningContext,
        *,
        bypass_hysteresis: bool = False,
    ) -> PlanCommitDelta | None:
        if self.is_closed():
            return None

        version_snap = self._input_version
        jeroen_key_gen_snap = self._jeroen_key_generation
        captured_epoch = ctx.twin_snap.param_epoch
        cv_state = execution_pipeline.resolve_active_cv_state(
            ctx.runtime_snapshot,
            ctx.bundle.telemetry,
            ctx.options_snapshot,
            ctx.hp_primary_activity,
            ctx.now_utc,
        )
        refreshed_cache: (
            ForecastCacheSnapshot | None
        ) = await self.forecast_fetcher.async_refresh_cache(
            ctx.runtime_snapshot.forecast_cache,
            now_utc=ctx.now_utc,
            schedule_entity_ids=_collect_schedule_entity_ids(ctx.options_snapshot),
            fetch_epex=(
                ctx.options_snapshot.optimization_goal is OptimizationGoal.EPEX
            ),
        )
        if self.is_closed():
            return None
        if self._input_version != version_snap:
            return self._stale_delta(
                refreshed_cache,
                jeroen_key_gen_snap=jeroen_key_gen_snap,
                runtime_snapshot=ctx.runtime_snapshot,
                captured_epoch=captured_epoch,
            )

        prev_plan = self.last_plan
        t_buf_raw = ctx.bundle.telemetry.t_buf_top_raw_c
        pipeline_input = planning_pipeline.PlanningPipelineInput(
            now_utc=ctx.now_utc,
            twin=ctx.twin_snap,
            runtime=replace(ctx.runtime_snapshot, forecast_cache=refreshed_cache),
            options=ctx.options_snapshot,
            ha_workday_today=self.forecast_fetcher.read_workday_today(),
            live_zones=ctx.bundle.live_zones,
            dhw_live=ctx.bundle.dhw_live,
            t_out_live_c=ctx.bundle.t_out_live_c,
            t_buf_top_cal_c=(
                t_buf_raw + ctx.buffer_offsets.buf_top_offset_c
                if t_buf_raw is not None
                else None
            ),
            wp_cooling_active=ctx.bundle.telemetry.wp_cooling_active,
            wp_cv_running_now=cv_state.wp_cv_running_now,
            active_cv_t_sup_c=cv_state.active_cv_t_sup_c,
            remaining_min_run_slots=cv_state.remaining_min_run_slots,
            remaining_min_off_slots=cv_state.remaining_min_off_slots,
            current_screen_small_pos=ctx.bundle.screen_small_pos,
            current_screen_large_pos=ctx.bundle.screen_large_pos,
            q_int_kt_now_w=ctx.bundle.q_int_kt_w,
            ac_defrosting=ctx.bundle.telemetry.ac_defrosting,
            was_solo_active=(
                dict(prev_plan.solo_active_zones) if prev_plan is not None else {}
            ),
            prev_office_intent=(
                prev_plan.control_intent.office_ac_intent
                if prev_plan is not None
                else None
            ),
            previous_plan=self.last_day_plan,
            previous_dhw_plan=self.last_dhw_plan,
            bypass_hysteresis=bool(bypass_hysteresis)
            or self.forecast_fetcher.last_epex_newly_covered_tomorrow,
            lat_deg=self._lat_deg,
            lon_deg=self._lon_deg,
            ac_available=ctx.bundle.telemetry.ac_hvac_mode is not None,
            tz_name=self._tz_name,
        )
        plan_output: planning_pipeline.PlanningPipelineOutput = (
            await self._hass.async_add_executor_job(
                planning_pipeline.run_planning_pipeline,
                pipeline_input,
            )
        )
        if self.is_closed():
            return None
        if self._input_version != version_snap:
            return self._stale_delta(
                refreshed_cache,
                jeroen_key_gen_snap=jeroen_key_gen_snap,
                runtime_snapshot=ctx.runtime_snapshot,
                captured_epoch=captured_epoch,
            )

        # Update plan outputs first so coordinator listeners read fresh state.
        self.last_plan = plan_output
        self.last_horizon = plan_output.horizon
        self.last_day_plan = plan_output.day_plan
        self.last_dhw_plan = plan_output.dhw_plan
        self.last_control_intent = plan_output.control_intent
        self._lockout_replan_for_intent = None
        return PlanCommitDelta(
            plan_output=plan_output,
            refreshed_cache=refreshed_cache,
            runtime_snapshot=ctx.runtime_snapshot,
            captured_epoch=captured_epoch,
            stale_only=False,
        )
