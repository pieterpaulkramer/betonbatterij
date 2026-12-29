"""Digital Twin maintenance runner decoupled from `BetonBatterijCoordinator`.

Owns `MaintenanceRunner` (holding only `_export_lock` and `_closed`), four
frozen outcome dataclasses, and `format_calibration_activity_message`. Speaks
strictly to `TwinRuntime` + `HomeAssistant` with zero `coordinator` imports and
zero `hass.services.async_call` calls; callers handle `publish_fit_update()`,
`async_flush_storage()`, and `logbook.log`. All SQLite telemetry reads,
calibration, evaluation, and export run off the event loop. Live 5-minute ticks
are skipped while maintenance holds or awaits `TwinRuntime._lock`, so no live
catch-up replay or nested lock is needed.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from homeassistant.exceptions import ServiceValidationError
from homeassistant.util import dt as dt_util

from ..const import (
    DOMAIN,
    EXPORT_DIR_DEFAULT,
    RINGBUFFER_ALL_COLS,
    RINGBUFFER_FLOAT_COLS,
    RINGBUFFER_INT_COLS,
    RINGBUFFER_ROWS,
    STEPS_PER_DAY,
)
from ..domain.contracts import (
    CalibrationZoneOutcome,
    PvGeometry,
    ZoneEvaluationReport,
)
from ..domain.twin.engine import CalibrationPlan, DigitalTwinEngine, Replay48hResult
from ..telemetry.backfill import (
    async_fetch_recorder_backfill_data,
    reconstruct_backfill_rows,
)
from ..telemetry.telemetry_export import (
    encode_telemetry_snapshot,
    export_engine_diagnostics,
)
from .persistence import capture_engine_snapshot

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from . import twin_runtime

_LOGGER = logging.getLogger(__name__)
_DAYS_LOOKBACK_EXTRA_STEPS: int = 12


def _unpack_eval_reports(
    eval_result: (
        Mapping[str, ZoneEvaluationReport | None]
        | tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None]
    ),
) -> tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None]:
    if isinstance(eval_result, Mapping):
        return eval_result.get("wk"), eval_result.get("kantoor")
    return eval_result


def _export_from_snapshot_sync(
    export_dir: str,
    columns: Mapping[str, Sequence[float | int]],
    engine_state: Mapping[str, Any],
    flow_rates_l_min: Mapping[str, float],
    lat_deg: float,
    lon_deg: float,
    pv_geometry: PvGeometry | None = None,
) -> tuple[str, str]:
    isolated_engine = DigitalTwinEngine(
        flow_rates_l_min=flow_rates_l_min,
        latitude_deg=lat_deg,
        longitude_deg=lon_deg,
        pv_peak_kwp=pv_geometry.peak_kwp if pv_geometry is not None else None,
        pv_tilt_deg=pv_geometry.tilt_deg if pv_geometry is not None else None,
        pv_azimuth_deg=pv_geometry.azimuth_deg if pv_geometry is not None else None,
    )
    isolated_engine.load_state_dict(engine_state)
    return export_engine_diagnostics(isolated_engine, export_dir, columns)


def format_calibration_activity_message(
    mode: str,
    elapsed_s: float,
    outcome: Mapping[str, Any],
    cop_diag: Mapping[str, Any] | None = None,
) -> str:
    """Format a concise Dutch Logbook summary for a calibration run."""
    mode_nl = "handmatig" if mode == "manual" else "wekelijks"
    duration_s = max(0, round(elapsed_s))
    if (
        outcome.get("empty")
        or outcome.get("aborted_stale_epoch")
        or outcome.get("blocked_by_seasonal_gate")
    ):
        skip_reason = str(outcome.get("reason", "overgeslagen")).strip()
        return f"Kalibratie overgeslagen ({mode_nl}, {duration_s}s) — {skip_reason}"

    parts: list[str] = []
    zone_outcomes: tuple[tuple[str, CalibrationZoneOutcome | None, bool], ...] = (
        ("wk", outcome.get("outcome_wk"), bool(outcome.get("accepted_wk", False))),
        (
            "kantoor",
            outcome.get("outcome_kantoor"),
            bool(outcome.get("accepted_kantoor", False)),
        ),
    )
    for zone_label, zone_outcome, fallback_accepted in zone_outcomes:
        is_accepted = (
            zone_outcome.accepted if zone_outcome is not None else fallback_accepted
        )
        status_nl = "geaccepteerd" if is_accepted else "geweigerd"
        detail: list[str] = []
        if zone_outcome is not None:
            j_eval_before_c = zone_outcome.holdout_before.overall_6h.j_eval_c
            j_eval_after_c = zone_outcome.holdout_after.overall_6h.j_eval_c
            if j_eval_before_c is not None and j_eval_after_c is not None:
                detail.append(f"{j_eval_before_c:.2f} -> {j_eval_after_c:.2f} °C")
            if not is_accepted:
                rejection_reason = zone_outcome.reason.strip()
                if rejection_reason:
                    detail.append(rejection_reason[:110])
        if detail:
            parts.append(f"{zone_label}: {status_nl} ({'; '.join(detail)})")
        else:
            parts.append(f"{zone_label}: {status_nl}")

    if (
        isinstance(cop_diag, Mapping)
        and isinstance(cop_diag.get("n_cv_runs"), int)
        and isinstance(cop_diag.get("n_dhw_runs"), int)
    ):
        cop_summary = f"COP: {cop_diag['n_cv_runs']} CV / {cop_diag['n_dhw_runs']} SWW"
        rmse_cop_14d = cop_diag.get("rmse_cop_14d")
        if isinstance(rmse_cop_14d, (int, float)):
            parts.append(f"{cop_summary} (RMSE {float(rmse_cop_14d):.2f})")
        else:
            parts.append(cop_summary)
    return f"Kalibratie afgerond ({mode_nl}, {duration_s}s) — {' | '.join(parts)}"


@dataclass(frozen=True, slots=True)
class BackfillOutcome:
    """Result of a cold-start Recorder/LTS backfill attempt."""

    rows_added: int
    fit_updated: bool
    should_flush: bool


@dataclass(frozen=True, slots=True)
class EvalRefreshOutcome:
    """Result of a 14-day hindcast evaluation refresh."""

    fit_updated: bool
    should_flush: bool


@dataclass(frozen=True, slots=True)
class CalibrationOutcome:
    """Result of a manual or weekly 3-phase MAP calibration run."""

    outcome: dict[str, Any]
    fit_updated: bool
    replan_needed: bool
    should_flush: bool
    activity_message: str | None = None
    activity_entity_id: str | None = None


@dataclass(frozen=True, slots=True)
class ParamMutationOutcome:
    """Result of a parameter rollback or Day-1 reset mutation."""

    applied: bool
    fit_updated: bool
    replan_needed: bool
    should_flush: bool
    activity_message: str | None = None
    activity_entity_id: str | None = None


def _rows_to_columns(
    rows: Sequence[Mapping[str, float | int]],
) -> dict[str, list[float | int]]:
    """Build columnar dict for the last `RINGBUFFER_ROWS` reconstructed rows."""
    window = rows[-RINGBUFFER_ROWS:]
    columns: dict[str, list[float | int]] = {
        col: [int(row.get(col, 0)) for row in window] for col in RINGBUFFER_INT_COLS
    }
    for col in RINGBUFFER_FLOAT_COLS:
        columns[col] = [float(row.get(col, math.nan)) for row in window]
    return columns


def _shutdown_calibration_outcome() -> dict[str, Any]:
    return {
        "accepted_wk": False,
        "accepted_kantoor": False,
        "reason": "Coordinator shut down.",
    }


class MaintenanceRunner:
    """Encapsulated off-loop twin maintenance runner with leaf `_export_lock`.

    Talks strictly to `TwinRuntime` and `HomeAssistant` without importing or
    calling back into `BetonBatterijCoordinator`, returning frozen outcome
    dataclasses so the coordinator controls publish -> flush -> logbook order.
    """

    def __init__(self, hass: HomeAssistant, twin: twin_runtime.TwinRuntime) -> None:
        """Initialize maintenance runner with HA handle and `TwinRuntime`."""
        self._hass = hass
        self._twin = twin
        self._export_lock = asyncio.Lock()
        self._closed: bool = False

    def close(self) -> None:
        """Mark the runner closed so in-flight and new jobs abort promptly."""
        self._closed = True

    def is_closed(self) -> bool:
        """Return whether `close()` has been called."""
        return self._closed

    async def async_run_cold_start_backfill(self) -> BackfillOutcome:
        """Run cold-start backfill under `twin.maintenance_session()`."""
        async with self._twin.maintenance_session() as twin_session:
            if self.is_closed() or self._twin.telemetry_store.row_count > 0:
                return BackfillOutcome(
                    rows_added=0, fit_updated=False, should_flush=False
                )

            now_utc = dt_util.utcnow().timestamp()
            entities = self._twin.entities
            room_sensors = dict(self._twin.room_sensors)
            engine = self._twin.engine
            staging_engine = DigitalTwinEngine(
                flow_rates_l_min=dict(self._twin.flow_rates_l_min),
                latitude_deg=engine.latitude_deg,
                longitude_deg=engine.longitude_deg,
                pv_peak_kwp=engine.pv_peak_kwp,
                pv_tilt_deg=engine.pv_tilt_deg,
                pv_azimuth_deg=engine.pv_azimuth_deg,
            )
            initial_state = engine.to_state_dict()
            fetched = await async_fetch_recorder_backfill_data(
                hass=self._hass,
                now_utc=now_utc,
                entities=entities,
                room_sensors=room_sensors,
            )
            if fetched is None or self.is_closed():
                return BackfillOutcome(
                    rows_added=0, fit_updated=False, should_flush=False
                )

            def _reconstruct_in_staging() -> list[dict[str, float | int]]:
                staging_engine.load_state_dict(initial_state)
                staging_engine.episode_bank.to_dict()
                rows = reconstruct_backfill_rows(
                    engine=staging_engine,
                    lts_series=fetched.lts_points,
                    lts_units=fetched.lts_units,
                    raw_events=fetched.raw_events,
                    lts_start_ts=fetched.lts_start_ts,
                    raw_start_ts=fetched.raw_start_ts,
                    end_ts=fetched.end_ts,
                    entities=entities,
                    room_sensors=room_sensors,
                )
                if rows:
                    staging_engine.refresh_14d_evaluation(_rows_to_columns(rows))
                return rows

            try:
                reconstructed_rows = await self._hass.async_add_executor_job(
                    _reconstruct_in_staging
                )
            except Exception as err:
                _LOGGER.warning(
                    "BetonBatterij cold-start backfill replay failed gracefully: %s",
                    err,
                )
                return BackfillOutcome(
                    rows_added=0, fit_updated=False, should_flush=False
                )

            if not reconstructed_rows or self.is_closed():
                return BackfillOutcome(
                    rows_added=0, fit_updated=False, should_flush=False
                )

            backfilled_rows = len(reconstructed_rows)
            telemetry_db = self._twin.telemetry_store.database
            await self._hass.async_add_executor_job(
                telemetry_db.append_rows, reconstructed_rows
            )
            if self.is_closed():
                return BackfillOutcome(
                    rows_added=backfilled_rows, fit_updated=False, should_flush=False
                )
            latest_row = max(reconstructed_rows, key=lambda row: int(row["ts_utc"]))
            latest_ts_utc = int(latest_row["ts_utc"])
            twin_session.finalize_backfill_swap(
                staging_engine,
                backfilled_rows=backfilled_rows,
                latest_ts_utc=latest_ts_utc,
                latest_row=latest_row,
            )
            return BackfillOutcome(
                rows_added=backfilled_rows, fit_updated=True, should_flush=True
            )

    async def async_refresh_14d_eval(
        self, *, flush_requested: bool = False
    ) -> EvalRefreshOutcome:
        """Refresh 14-day hindcast evaluation reports off the event loop."""
        async with self._twin.maintenance_session():
            if self.is_closed() or (
                self._twin.telemetry_store.row_count == 0 and not flush_requested
            ):
                return EvalRefreshOutcome(fit_updated=False, should_flush=False)
            if self._twin.telemetry_store.row_count == 0:
                return EvalRefreshOutcome(fit_updated=True, should_flush=True)

            engine = self._twin.engine
            calibration_context = engine.capture_calibration_context()
            param_epoch = engine.param_epoch
            telemetry_db = self._twin.telemetry_store.database

            def _extract_and_eval() -> (
                Mapping[str, ZoneEvaluationReport | None]
                | tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None]
            ):
                columns = telemetry_db.get_columns(RINGBUFFER_ROWS)
                if not columns.get("ts_utc"):
                    return (None, None)
                return engine.compute_14d_evaluation_reports(
                    columns, calibration_context
                )

            raw_reports = await self._hass.async_add_executor_job(_extract_and_eval)
            if self.is_closed():
                return EvalRefreshOutcome(fit_updated=False, should_flush=False)

            report_wk, report_kt = _unpack_eval_reports(raw_reports)
            if report_wk is not None and report_kt is not None:
                engine.apply_14d_evaluation_reports(
                    report_wk,
                    report_kt,
                    expected_param_epoch=param_epoch,
                )
            return EvalRefreshOutcome(fit_updated=True, should_flush=flush_requested)

    async def async_run_calibration(
        self,
        *,
        mode: Literal["manual", "auto_weekly"] = "manual",
        inhibit_reason: str | None = None,
    ) -> CalibrationOutcome:
        """Run 3-phase MAP calibration with direct `inhibit_reason` and epoch check."""
        async with self._twin.maintenance_session():
            if self.is_closed():
                return CalibrationOutcome(
                    outcome=_shutdown_calibration_outcome(),
                    fit_updated=False,
                    replan_needed=False,
                    should_flush=False,
                )
            if mode == "auto_weekly" and self._twin.telemetry_store.row_count == 0:
                return CalibrationOutcome(
                    outcome={
                        "accepted_wk": False,
                        "accepted_kantoor": False,
                        "reason": "Empty ringbuffer.",
                    },
                    fit_updated=False,
                    replan_needed=False,
                    should_flush=False,
                )
            engine = self._twin.engine
            calibration_context = engine.capture_calibration_context()
            epoch_before = engine.param_epoch
            telemetry_db = self._twin.telemetry_store.database

            start_perf_s = time.perf_counter()

            def _extract_and_plan() -> CalibrationPlan:
                columns = telemetry_db.get_columns(RINGBUFFER_ROWS)
                return engine.compute_calibration_plan(
                    columns,
                    calibration_context,
                    mode,
                    inhibit_reason=inhibit_reason,
                )

            calibration_result: CalibrationPlan = (
                await self._hass.async_add_executor_job(_extract_and_plan)
            )
            elapsed_s = time.perf_counter() - start_perf_s
            _LOGGER.info(
                "BetonBatterij %s calibration solver completed in %.2f s",
                mode,
                elapsed_s,
            )

            if self.is_closed():
                return CalibrationOutcome(
                    outcome=_shutdown_calibration_outcome(),
                    fit_updated=False,
                    replan_needed=False,
                    should_flush=False,
                )

            outcome: dict[str, Any] = engine.apply_calibration_plan(calibration_result)

            raw_cop_diag = engine.cop_diagnostics
            cop_diag: dict[str, Any] | None = (
                dict(raw_cop_diag) if isinstance(raw_cop_diag, Mapping) else None
            )
            epoch_after = engine.param_epoch
            accepted_any = bool(
                outcome.get("accepted_wk") or outcome.get("accepted_kantoor")
            )
            activity_message = format_calibration_activity_message(
                mode, elapsed_s, outcome, cop_diag
            )
            return CalibrationOutcome(
                outcome=outcome,
                fit_updated=True,
                replan_needed=(epoch_after != epoch_before or accepted_any),
                should_flush=True,
                activity_message=activity_message,
                activity_entity_id="button.betonbatterij_herbereken_parameters",
            )

    async def _async_param_mutation(
        self,
        *,
        operation: Literal["rollback", "reset"],
    ) -> ParamMutationOutcome:
        async with self._twin.maintenance_session():
            if self.is_closed():
                return ParamMutationOutcome(
                    applied=False,
                    fit_updated=False,
                    replan_needed=False,
                    should_flush=False,
                )
            engine = self._twin.engine
            if operation == "rollback" and not engine.rollback_parameters(columns=None):
                return ParamMutationOutcome(
                    applied=False,
                    fit_updated=False,
                    replan_needed=False,
                    should_flush=False,
                )
            if operation == "reset":
                engine.reset_parameters(columns=None)

            calibration_context = engine.capture_calibration_context()
            param_epoch = engine.param_epoch
            telemetry_db = self._twin.telemetry_store.database

            replay_48h: Replay48hResult | None = None
            report_wk: ZoneEvaluationReport | None = None
            report_kt: ZoneEvaluationReport | None = None
            if self._twin.telemetry_store.row_count > 0:

                def _extract_and_eval() -> tuple[
                    Replay48hResult | None,
                    Mapping[str, ZoneEvaluationReport | None]
                    | tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None],
                ]:
                    columns = telemetry_db.get_columns(RINGBUFFER_ROWS)
                    if not columns.get("ts_utc"):
                        return None, (None, None)
                    computed_replay = DigitalTwinEngine.compute_48h_replay(
                        columns, calibration_context
                    )
                    eval_reports = engine.compute_14d_evaluation_reports(
                        columns, calibration_context
                    )
                    return computed_replay, eval_reports

                (
                    replay_48h,
                    raw_eval_reports,
                ) = await self._hass.async_add_executor_job(_extract_and_eval)
                report_wk, report_kt = _unpack_eval_reports(raw_eval_reports)

            if self.is_closed():
                return ParamMutationOutcome(
                    applied=False,
                    fit_updated=False,
                    replan_needed=False,
                    should_flush=False,
                )
            if replay_48h is not None and engine.param_epoch == param_epoch:
                engine.apply_48h_replay(replay_48h)
            if report_wk is not None and report_kt is not None:
                engine.apply_14d_evaluation_reports(
                    report_wk,
                    report_kt,
                    expected_param_epoch=param_epoch,
                )
            if operation == "rollback":
                activity_message = "Parameters hersteld naar vorige snapshot (rollback)"
                button_entity_id = "button.betonbatterij_rollback_parameters"
            else:
                activity_message = "Parameters teruggezet naar Day-1 priors (reset)"
                button_entity_id = "button.betonbatterij_reset_parameters"
            return ParamMutationOutcome(
                applied=True,
                fit_updated=True,
                replan_needed=True,
                should_flush=True,
                activity_message=activity_message,
                activity_entity_id=button_entity_id,
            )

    async def async_run_rollback(self) -> ParamMutationOutcome:
        """Restore previous parameter snapshot with off-loop 14d evaluation."""
        return await self._async_param_mutation(operation="rollback")

    async def async_run_reset(self) -> ParamMutationOutcome:
        """Reset parameters to Day-1 priors with off-loop 14d evaluation."""
        return await self._async_param_mutation(operation="reset")

    async def async_run_csv_export(
        self,
        export_dir: str = EXPORT_DIR_DEFAULT,
    ) -> tuple[str, str]:
        """Snapshot engine on-loop and read SQLite + export CSV/JSON in executor."""
        async with self._export_lock:
            if self.is_closed():
                raise ServiceValidationError(
                    translation_domain=DOMAIN,
                    translation_key="entry_not_loaded",
                )
            engine = self._twin.engine
            flow_rates_l_min = dict(self._twin.flow_rates_l_min)
            lat_deg = engine.latitude_deg
            lon_deg = engine.longitude_deg
            pv_geometry = engine.pv_geometry
            engine_state_snapshot = engine.to_state_dict(include_episode_bank=False)
            telemetry_db = self._twin.telemetry_store.database

            def _extract_and_export() -> tuple[str, str]:
                columns = telemetry_db.get_columns(RINGBUFFER_ROWS)
                return _export_from_snapshot_sync(
                    export_dir,
                    columns,
                    engine_state_snapshot,
                    flow_rates_l_min,
                    lat_deg,
                    lon_deg,
                    pv_geometry,
                )

            csv_path, json_path = await self._hass.async_add_executor_job(
                _extract_and_export
            )
            _LOGGER.info(
                "Exported BetonBatterij diagnostics to %s and %s", csv_path, json_path
            )
            return csv_path, json_path

    async def async_build_telemetry_snapshot(
        self,
        *,
        days: int | None = None,
        include_lts: bool = True,
        include_episode_bank: bool = True,
    ) -> dict[str, Any]:
        """Capture a PII-free, compressed telemetry + engine snapshot off-loop."""
        fetch_rows = (
            RINGBUFFER_ROWS
            if days is None
            else min(RINGBUFFER_ROWS, days * STEPS_PER_DAY + _DAYS_LOOKBACK_EXTRA_STEPS)
        )
        if self.is_closed():
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="entry_not_loaded",
            )
        stats = self._twin.telemetry_store.stats
        telemetry_db = self._twin.telemetry_store.database
        flow_rates_l_min = dict(self._twin.flow_rates_l_min)
        engine_state, episode_bank = capture_engine_snapshot(
            self._twin.engine, include_episode_bank=include_episode_bank
        )
        captured_at_utc = int(dt_util.utcnow().timestamp())

        def _extract_and_encode() -> dict[str, Any]:
            if stats.latest_ts_utc > 0:
                columns = telemetry_db.get_columns(
                    fetch_rows, max_ts_utc=stats.latest_ts_utc
                )
            else:
                columns = {col: [] for col in RINGBUFFER_ALL_COLS}
            return encode_telemetry_snapshot(
                columns=columns,
                total_ringbuffer_rows=stats.row_count,
                flow_rates_l_min=flow_rates_l_min,
                engine_state=engine_state,
                episode_bank=episode_bank,
                captured_at_utc=captured_at_utc,
                days=days,
                include_lts=include_lts,
                include_episode_bank=include_episode_bank,
            )

        result: dict[str, Any] = await self._hass.async_add_executor_job(
            _extract_and_encode
        )
        return result


__all__ = [
    "BackfillOutcome",
    "CalibrationOutcome",
    "EvalRefreshOutcome",
    "MaintenanceRunner",
    "ParamMutationOutcome",
    "format_calibration_activity_message",
]
