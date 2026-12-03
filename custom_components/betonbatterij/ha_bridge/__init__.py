"""Home Assistant bridge layer for BetonBatterij (Layer 1 + Layer 2a).

Exports the typed multi-rate coordinator, actuator adapter, forecast fetcher,
live HA state reader, Dutch status formatter, Layer-1 maintenance jobs,
watchdog & HA Repairs manager, atomic persistence stores, event-weighted
accumulator, clock-jump guard, row utilities, and columnar ring buffer.
"""

from __future__ import annotations

from . import snapshot
from .accumulator import (
    HydraulicPowerAccumulator,
    HydraulicWindowSummary,
    StepSignalAccumulator,
    WaxValveTracker,
    WindowAccumulatorCore,
    WindowCloseResult,
)
from .actuators import ActuatorAdapter
from .clock import ClockJumpGuard
from .coordinator import BetonBatterijCoordinator
from .forecast_fetcher import ForecastFetcher
from .ha_state_reader import (
    LiveTelemetryBundle,
    read_heated_zones,
    read_live_bundle,
    read_valve_states,
)
from .maintenance import (
    async_build_telemetry_snapshot,
    async_refresh_14d_eval,
    async_run_calibration_job,
    async_run_cold_start_maintenance,
    async_run_csv_export,
    async_run_reset,
    async_run_rollback,
    decode_telemetry_snapshot,
    format_calibration_activity_message,
)
from .persistence import BetonBatterijPersistence, RuntimeStateStore
from .row_utils import (
    apply_engine_outputs_to_row,
    extract_flow_rates_from_entry,
    make_empty_raw_row,
    sanitize_json_value,
)
from .snapshot import CoordinatorSnapshot
from .status_formatting import (
    REASON_CODE_NL,
    format_day_plan_state,
    format_hub_status_nl,
    format_zone_reason_nl,
    reason_to_nl,
)
from .storage_ring import ColumnarRingBuffer
from .watchdog import (
    RepairSignals,
    WatchdogCheckResult,
    WatchdogManager,
    ZoneHealthStatus,
)

__all__ = [
    "REASON_CODE_NL",
    "ActuatorAdapter",
    "BetonBatterijCoordinator",
    "BetonBatterijPersistence",
    "ClockJumpGuard",
    "ColumnarRingBuffer",
    "CoordinatorSnapshot",
    "ForecastFetcher",
    "HydraulicPowerAccumulator",
    "HydraulicWindowSummary",
    "LiveTelemetryBundle",
    "RepairSignals",
    "RuntimeStateStore",
    "StepSignalAccumulator",
    "WatchdogCheckResult",
    "WatchdogManager",
    "WaxValveTracker",
    "WindowAccumulatorCore",
    "WindowCloseResult",
    "ZoneHealthStatus",
    "apply_engine_outputs_to_row",
    "async_build_telemetry_snapshot",
    "async_refresh_14d_eval",
    "async_run_calibration_job",
    "async_run_cold_start_maintenance",
    "async_run_csv_export",
    "async_run_reset",
    "async_run_rollback",
    "decode_telemetry_snapshot",
    "extract_flow_rates_from_entry",
    "format_calibration_activity_message",
    "format_day_plan_state",
    "format_hub_status_nl",
    "format_zone_reason_nl",
    "make_empty_raw_row",
    "read_heated_zones",
    "read_live_bundle",
    "read_valve_states",
    "reason_to_nl",
    "sanitize_json_value",
    "snapshot",
]
