"""Diagnostics support for BetonBatterij (Integration Quality Scale Gold).

Exports a single-pass JSON-sanitized (`primitives.to_jsonable`), redacted
snapshot of coordinator configuration, clock-guard health, SQLite telemetry
storage status, active thermal zone states, COP parameters, 14-day hindcast
metrics, and PII-free runtime diagnostics read directly from typed
`CoordinatorSnapshot`.
"""

from __future__ import annotations

from typing import Any

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.core import HomeAssistant

from . import BetonBatterijConfigEntry, const
from .domain.control_contracts import PrimaryActivity, SecondaryActivity
from .domain.primitives import to_jsonable
from .runtime.snapshot import CoordinatorSnapshot

# Redact personal schedule entity names and optional API keys.
TO_REDACT: frozenset[str] = frozenset(
    {
        "entity_id",
        const.CONF_JEROEN_API_KEY,
        "latitude",
        "longitude",
        "schedule_entity_id",
        "unique_id",
    }
)


def _build_layer2a_section(
    snapshot: CoordinatorSnapshot | None,
    *,
    active_control_fallback: bool = False,
) -> dict[str, Any]:
    """Build PII-free control diagnostics strictly from `CoordinatorSnapshot`."""
    if snapshot is None:
        return {
            "system_mode": None,
            "effective_mode": None,
            "forecast_quality": None,
            "cooling_active": False,
            "active_control": bool(active_control_fallback),
            "dhw_active": False,
            "legionella_active": False,
            "primary_activity": None,
            "secondary_activity": None,
            "eeprom_writes_24h": 0,
            "active_problem_codes": [],
            "active_override_zones": [],
            "mhi_override_active": False,
            "last_heartbeat_utc": None,
            "status_summary_nl": "",
            "kpi": None,
            "battery_charge": None,
            "day_plan_summary": None,
            "dhw_plan": None,
            "legionella_plan": None,
        }

    day_plan = snapshot.day_plan
    if day_plan is not None:
        day_plan_summary: dict[str, Any] | None = {
            "created_ts_utc": day_plan.created_ts_utc,
            "mode": day_plan.mode,
            "param_epoch": day_plan.param_epoch,
            "slot_count": len(day_plan.slots),
            "block_count": len(day_plan.blocks),
            "compute_time_ms": day_plan.compute_time_ms,
            "eff_heat_now_ct_kwh": day_plan.eff_heat_now_ct_kwh,
            "best_block_eff_heat_ct_kwh": day_plan.best_block_eff_heat_ct_kwh,
            "best_block_start_utc": day_plan.best_block_start_utc,
            "has_live_epex_prices": day_plan.has_live_epex_prices,
            "epex_settled_slots": snapshot.horizon_epex_settled_slots,
            "price_forecast_slots": snapshot.horizon_price_forecast_slots,
            "objective": day_plan.objective,
        }
    else:
        day_plan_summary = None

    if snapshot.step_plan is not None:
        primary_activity = str(snapshot.step_plan.primary_activity)
        secondary_activity = str(snapshot.step_plan.secondary_activity)
        eeprom_writes_24h = snapshot.step_plan.eeprom_writes_24h
    else:
        primary_activity = str(PrimaryActivity.IDLE)
        secondary_activity = str(SecondaryActivity.IDLE)
        eeprom_writes_24h = 0

    return {
        "system_mode": snapshot.mode.configured_mode,
        "effective_mode": snapshot.mode.effective_mode,
        "forecast_quality": snapshot.forecast_quality,
        "cooling_active": snapshot.mode.cooling_active,
        "active_control": snapshot.active_control,
        "dhw_active": snapshot.dhw_active,
        "legionella_active": snapshot.legionella_active,
        "primary_activity": primary_activity,
        "secondary_activity": secondary_activity,
        "eeprom_writes_24h": eeprom_writes_24h,
        "active_problem_codes": list(snapshot.active_problem_codes),
        "active_override_zones": list(snapshot.active_override_zones),
        "mhi_override_active": snapshot.mhi_override_active,
        "last_heartbeat_utc": snapshot.heartbeat_utc,
        "status_summary_nl": snapshot.status_summary_nl,
        "kpi": snapshot.kpi,
        "battery_charge": snapshot.battery_charge,
        "day_plan_summary": day_plan_summary,
        "dhw_plan": snapshot.dhw_plan,
        "legionella_plan": snapshot.legionella_plan,
    }


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant,  # noqa: ARG001
    entry: BetonBatterijConfigEntry,
) -> dict[str, Any]:
    """Return redacted, single-pass JSON-sanitized diagnostics."""
    coordinator = entry.runtime_data
    stats = coordinator.telemetry_store.stats
    engine = coordinator.engine
    if isinstance(coordinator.data, CoordinatorSnapshot):
        snapshot: CoordinatorSnapshot | None = coordinator.data
    else:
        snapshot = None

    active_control_fallback = coordinator.runtime_state.active_control

    if snapshot is not None:
        wk_zone_snapshot = snapshot.wk
        kt_zone_snapshot = snapshot.kt
    else:
        wk_zone_snapshot = engine.get_zone_snapshot("wk")
        kt_zone_snapshot = engine.get_zone_snapshot("kantoor")

    payload: dict[str, Any] = {
        "local_config_loaded": coordinator.local_config_loaded,
        "entry_options": dict(entry.options),
        "flow_rates_l_min": dict(coordinator.flow_rates_l_min),
        "auto_calibrate_enabled": coordinator.auto_calibrate_enabled,
        "clock_guard": {
            "last_accepted_utc": coordinator.clock_guard.last_accepted_utc,
            "ntp_synced": coordinator.clock_guard.ntp_synced,
            "rejected_ticks": coordinator.clock_guard.rejected_ticks,
        },
        "ringbuffer": {
            "storage_backend": "sqlite",
            "db_filename": const.TELEMETRY_DB_FILENAME,
            "row_count": stats.row_count,
            "retention_days": const.RINGBUFFER_DAYS,
            "oldest_ts_utc": stats.oldest_ts_utc,
            "latest_ts_utc": stats.latest_ts_utc,
        },
        "zones": {
            "wk": wk_zone_snapshot,
            "kantoor": kt_zone_snapshot,
        },
        "zone_fit_diagnostics": {
            "wk": engine.get_zone_fit_diagnostics("wk"),
            "kantoor": engine.get_zone_fit_diagnostics("kantoor"),
        },
        "buffer_offsets": engine.buffer_offsets,
        "cop_params": engine.cop_params,
        "cop_diagnostics": engine.cop_diagnostics,
        "evaluation_14d": {
            "wk": engine.get_zone_eval_report("wk"),
            "kantoor": engine.get_zone_eval_report("kantoor"),
        },
        "calibration_history_count": len(engine.calibration_history),
        "layer2a": _build_layer2a_section(
            snapshot, active_control_fallback=active_control_fallback
        ),
    }
    redacted: dict[str, Any] = async_redact_data(to_jsonable(payload), TO_REDACT)
    return redacted
