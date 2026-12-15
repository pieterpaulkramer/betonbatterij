"""Digital Twin maintenance jobs extracted from `BetonBatterijCoordinator`.

Owns cold-start backfill (serialized under outermost `calibration_lock`),
3-phase MAP calibration with direct `inhibit_reason`, 14-day hindcast
evaluation refresh, rollback/reset, and isolated CSV/JSON diagnostics export.
All SQLite telemetry reads, calibration, evaluation, and export run off the
event loop.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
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
from ..domain.twin.evaluation import SPINUP_48H_STEPS
from .backfill import async_fetch_recorder_backfill_data, reconstruct_backfill_rows
from .persistence import capture_engine_snapshot
from .row_utils import apply_engine_outputs_to_row
from .telemetry_export import encode_telemetry_snapshot, export_engine_diagnostics

if TYPE_CHECKING:
    from .coordinator import BetonBatterijCoordinator
    from .telemetry_db import TelemetryDatabase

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


async def async_log_activity(
    coordinator: BetonBatterijCoordinator,
    message: str,
    *,
    entity_id: str,
) -> None:
    """Record a concise activity entry in Home Assistant's Logbook."""
    _LOGGER.info("BetonBatterij activity: %s", message)
    services = coordinator.hass.services
    if not services.has_service("logbook", "log"):
        return
    try:
        await services.async_call(
            "logbook",
            "log",
            {
                "name": "BetonBatterij",
                "message": message,
                "entity_id": entity_id,
                "domain": DOMAIN,
            },
            blocking=False,
        )
    except Exception as err:
        _LOGGER.debug("Skipping logbook activity entry: %s", err)


def _replay_rows_into_engine(
    engine: DigitalTwinEngine,
    columns: Mapping[str, Sequence[float | int]],
) -> list[dict[str, float | int]]:
    """Step `engine` through chronological rows in `columns` and return updated rows."""
    ts_col = columns.get("ts_utc", ())
    updated_rows: list[dict[str, float | int]] = []
    for row_index, ts_val in enumerate(ts_col):
        live_row: dict[str, float | int] = {
            col_name: col_values[row_index]
            for col_name, col_values in columns.items()
            if row_index < len(col_values)
        }
        try:
            outputs = engine.process_5m_window(live_row)
            apply_engine_outputs_to_row(live_row, outputs, engine=engine)
        except Exception as err:
            _LOGGER.debug(
                "Skipping live row replay at ts=%d: %s",
                int(ts_val),
                err,
            )
        updated_rows.append(live_row)
    return updated_rows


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


def _commit_backfill_and_replay_live(
    telemetry_db: TelemetryDatabase,
    staging_engine: DigitalTwinEngine,
    reconstructed_rows: Sequence[dict[str, float | int]],
) -> tuple[int, dict[str, float | int]]:
    """Replay any newer live ticks and commit all backfill rows in one step."""
    replayed_latest_row = max(reconstructed_rows, key=lambda row: int(row["ts_utc"]))
    replayed_latest_ts = int(replayed_latest_row["ts_utc"])
    live_columns = telemetry_db.get_columns(
        RINGBUFFER_ROWS, min_ts_utc=replayed_latest_ts + 1
    )
    rows_to_write: list[dict[str, float | int]] = list(reconstructed_rows)
    if live_columns.get("ts_utc"):
        updated_rows = _replay_rows_into_engine(staging_engine, live_columns)
        rows_to_write.extend(updated_rows)
        replayed_latest_row = updated_rows[-1]
        replayed_latest_ts = int(replayed_latest_row["ts_utc"])
    telemetry_db.append_rows(rows_to_write)
    return replayed_latest_ts, replayed_latest_row


def _finalize_backfill_engine_swap(
    coordinator: BetonBatterijCoordinator,
    staging_engine: DigitalTwinEngine,
    *,
    backfilled_rows: int,
    latest_ts_utc: int,
    latest_row: dict[str, float | int],
    existing_last_ts: int,
) -> None:
    _LOGGER.info(
        "BetonBatterij cold-start backfill completed: %d 5-minute rows reconstructed.",
        backfilled_rows,
    )
    staging_engine.update_flow_rates(coordinator.flow_rates_l_min)
    coordinator.replace_engine(staging_engine)
    if latest_ts_utc > 0:
        coordinator.clock_guard.record_bridged_utc(latest_ts_utc, time.monotonic())
    if latest_ts_utc >= existing_last_ts:
        coordinator.last_raw_row = latest_row


def _shutdown_calibration_outcome() -> dict[str, Any]:
    return {
        "accepted_wk": False,
        "accepted_kantoor": False,
        "reason": "Coordinator shut down.",
    }


async def async_run_cold_start_maintenance(
    coordinator: BetonBatterijCoordinator,
) -> int:
    """Run cold-start backfill under outermost `calibration_lock`."""
    async with coordinator.calibration_lock:
        if coordinator.is_shut_down() or coordinator.telemetry_store.row_count > 0:
            return 0

        now_utc = dt_util.utcnow().timestamp()
        entities = coordinator.entities
        room_sensors = dict(coordinator.room_sensors)
        staging_engine = DigitalTwinEngine(
            flow_rates_l_min=dict(coordinator.flow_rates_l_min),
            latitude_deg=coordinator.engine.latitude_deg,
            longitude_deg=coordinator.engine.longitude_deg,
            pv_peak_kwp=coordinator.engine.pv_peak_kwp,
            pv_tilt_deg=coordinator.engine.pv_tilt_deg,
            pv_azimuth_deg=coordinator.engine.pv_azimuth_deg,
        )
        initial_state = coordinator.engine.to_state_dict()
        fetched = await async_fetch_recorder_backfill_data(
            hass=coordinator.hass,
            now_utc=now_utc,
            entities=entities,
            room_sensors=room_sensors,
        )
        if fetched is None or coordinator.is_shut_down():
            return 0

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
            reconstructed_rows = await coordinator.async_run_in_executor(
                _reconstruct_in_staging
            )
        except Exception as err:
            _LOGGER.warning(
                "BetonBatterij cold-start backfill replay failed gracefully: %s",
                err,
            )
            return 0

        if not reconstructed_rows or coordinator.is_shut_down():
            return 0

        backfilled_rows = len(reconstructed_rows)
        telemetry_db = coordinator.telemetry_store.database

        # Commit SQLite rows, replay any newer live ticks, and swap the warm
        # engine atomically under `window_apply_lock`.
        async with coordinator.window_apply_lock:
            if coordinator.is_shut_down():
                return 0
            existing_last_ts = int(coordinator.last_raw_row.get("ts_utc", 0) or 0)
            latest_ts_utc, latest_row = await coordinator.async_run_in_executor(
                _commit_backfill_and_replay_live,
                telemetry_db,
                staging_engine,
                reconstructed_rows,
            )
            _finalize_backfill_engine_swap(
                coordinator,
                staging_engine,
                backfilled_rows=backfilled_rows,
                latest_ts_utc=latest_ts_utc,
                latest_row=latest_row,
                existing_last_ts=existing_last_ts,
            )

        coordinator.publish_fit_update()
        if not coordinator.is_shut_down():
            await coordinator.async_flush_storage()
        return backfilled_rows


async def async_refresh_14d_eval(
    coordinator: BetonBatterijCoordinator, *, flush: bool = False
) -> None:
    """Refresh 14-day hindcast evaluation reports off the event loop."""
    async with coordinator.calibration_lock:
        if coordinator.is_shut_down() or (
            coordinator.telemetry_store.row_count == 0 and not flush
        ):
            return
        if coordinator.telemetry_store.row_count == 0:
            coordinator.publish_fit_update()
            if not coordinator.is_shut_down():
                await coordinator.async_flush_storage()
            return

        calibration_context = coordinator.engine.capture_calibration_context()
        param_epoch = coordinator.engine.param_epoch
        telemetry_db = coordinator.telemetry_store.database

        def _extract_and_eval() -> (
            Mapping[str, ZoneEvaluationReport | None]
            | tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None]
        ):
            columns = telemetry_db.get_columns(RINGBUFFER_ROWS)
            if not columns.get("ts_utc"):
                return (None, None)
            return coordinator.engine.compute_14d_evaluation_reports(
                columns, calibration_context
            )

        raw_reports = await coordinator.async_run_in_executor(_extract_and_eval)
        if coordinator.is_shut_down():
            return

        report_wk, report_kt = _unpack_eval_reports(raw_reports)
        if report_wk is not None and report_kt is not None:
            coordinator.engine.apply_14d_evaluation_reports(
                report_wk,
                report_kt,
                expected_param_epoch=param_epoch,
            )
        coordinator.publish_fit_update()
        if flush and not coordinator.is_shut_down():
            await coordinator.async_flush_storage()


async def async_run_calibration_job(
    coordinator: BetonBatterijCoordinator,
    *,
    mode: Literal["manual", "auto_weekly"] = "manual",
    inhibit_reason: str | None = None,
) -> dict[str, Any]:
    """Run 3-phase MAP calibration with direct `inhibit_reason` and epoch check."""
    async with coordinator.calibration_lock:
        if coordinator.is_shut_down():
            return _shutdown_calibration_outcome()
        if mode == "auto_weekly" and coordinator.telemetry_store.row_count == 0:
            return {
                "accepted_wk": False,
                "accepted_kantoor": False,
                "reason": "Empty ringbuffer.",
            }
        calibration_context = coordinator.engine.capture_calibration_context()
        epoch_before = coordinator.engine.param_epoch
        telemetry_db = coordinator.telemetry_store.database

        start_perf_s = time.perf_counter()
        extra_kwargs: dict[str, Any] = {}
        if inhibit_reason is not None:
            extra_kwargs["inhibit_reason"] = inhibit_reason

        def _extract_and_plan() -> CalibrationPlan:
            columns = telemetry_db.get_columns(RINGBUFFER_ROWS)
            return coordinator.engine.compute_calibration_plan(
                columns,
                calibration_context,
                mode,
                **extra_kwargs,
            )

        calibration_result: CalibrationPlan = await coordinator.async_run_in_executor(
            _extract_and_plan
        )
        elapsed_s = time.perf_counter() - start_perf_s
        _LOGGER.info(
            "BetonBatterij %s calibration solver completed in %.2f s",
            mode,
            elapsed_s,
        )

        if coordinator.is_shut_down():
            return _shutdown_calibration_outcome()

        if calibration_result.accepted_any:
            async with coordinator.window_apply_lock:
                if coordinator.is_shut_down():
                    return _shutdown_calibration_outcome()
                recent_columns: (
                    Mapping[str, Sequence[float | int]] | None
                ) = await coordinator.telemetry_store.async_get_columns(
                    SPINUP_48H_STEPS
                )
                if coordinator.is_shut_down():
                    return _shutdown_calibration_outcome()
                outcome: dict[str, Any] = coordinator.engine.apply_calibration_plan(
                    calibration_result, recent_columns
                )
        else:
            outcome = coordinator.engine.apply_calibration_plan(
                calibration_result, None
            )

        raw_cop_diag = coordinator.engine.cop_diagnostics
        cop_diag: dict[str, Any] | None = (
            dict(raw_cop_diag) if isinstance(raw_cop_diag, Mapping) else None
        )
        epoch_after = coordinator.engine.param_epoch
        accepted_any = bool(
            outcome.get("accepted_wk") or outcome.get("accepted_kantoor")
        )
        coordinator.publish_fit_update(
            replan=(epoch_after != epoch_before or accepted_any)
        )

        if not coordinator.is_shut_down():
            await coordinator.async_flush_storage()
        activity_message = format_calibration_activity_message(
            mode, elapsed_s, outcome, cop_diag
        )
        await async_log_activity(
            coordinator,
            activity_message,
            entity_id="button.betonbatterij_herbereken_parameters",
        )
        return outcome


async def _async_param_mutation(
    coordinator: BetonBatterijCoordinator,
    *,
    operation: Literal["rollback", "reset"],
) -> bool:
    async with coordinator.calibration_lock:
        if coordinator.is_shut_down():
            return False
        if operation == "rollback" and not coordinator.engine.rollback_parameters(
            columns=None
        ):
            return False
        if operation == "reset":
            coordinator.engine.reset_parameters(columns=None)

        calibration_context = coordinator.engine.capture_calibration_context()
        param_epoch = coordinator.engine.param_epoch
        telemetry_db = coordinator.telemetry_store.database

        replay_48h: Replay48hResult | None = None
        report_wk: ZoneEvaluationReport | None = None
        report_kt: ZoneEvaluationReport | None = None
        if coordinator.telemetry_store.row_count > 0:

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
                eval_reports = coordinator.engine.compute_14d_evaluation_reports(
                    columns, calibration_context
                )
                return computed_replay, eval_reports

            replay_48h, raw_eval_reports = await coordinator.async_run_in_executor(
                _extract_and_eval
            )
            report_wk, report_kt = _unpack_eval_reports(raw_eval_reports)

        if coordinator.is_shut_down():
            return False
        if replay_48h is not None and coordinator.engine.param_epoch == param_epoch:
            async with coordinator.window_apply_lock:
                if coordinator.is_shut_down():
                    return False
                catchup_columns = await coordinator.telemetry_store.async_get_columns(
                    SPINUP_48H_STEPS
                )
                if coordinator.is_shut_down():
                    return False
                if coordinator.engine.param_epoch == param_epoch:
                    coordinator.engine.apply_48h_replay(
                        replay_48h, catchup_columns=catchup_columns
                    )
        if report_wk is not None and report_kt is not None:
            coordinator.engine.apply_14d_evaluation_reports(
                report_wk,
                report_kt,
                expected_param_epoch=param_epoch,
            )
        coordinator.publish_fit_update(replan=True)

        if not coordinator.is_shut_down():
            await coordinator.async_flush_storage()
        if operation == "rollback":
            activity_message = "Parameters hersteld naar vorige snapshot (rollback)"
            button_entity_id = "button.betonbatterij_rollback_parameters"
        else:
            activity_message = "Parameters teruggezet naar Day-1 priors (reset)"
            button_entity_id = "button.betonbatterij_reset_parameters"
        await async_log_activity(
            coordinator, activity_message, entity_id=button_entity_id
        )
        return True


async def async_run_rollback(coordinator: BetonBatterijCoordinator) -> bool:
    """Restore previous parameter snapshot with off-loop 14d evaluation."""
    return await _async_param_mutation(coordinator, operation="rollback")


async def async_run_reset(coordinator: BetonBatterijCoordinator) -> None:
    """Reset parameters to Day-1 priors with off-loop 14d evaluation."""
    await _async_param_mutation(coordinator, operation="reset")


async def async_run_csv_export(
    coordinator: BetonBatterijCoordinator,
    export_dir: str = EXPORT_DIR_DEFAULT,
) -> tuple[str, str]:
    """Snapshot engine on-loop and read SQLite + export CSV/JSON in executor."""
    async with coordinator.export_lock:
        if coordinator.is_shut_down():
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="entry_not_loaded",
            )
        flow_rates_l_min = dict(coordinator.flow_rates_l_min)
        lat_deg = coordinator.engine.latitude_deg
        lon_deg = coordinator.engine.longitude_deg
        pv_geometry = coordinator.engine.pv_geometry
        engine_state_snapshot = coordinator.engine.to_state_dict(
            include_episode_bank=False
        )
        telemetry_db = coordinator.telemetry_store.database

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

        csv_path, json_path = await coordinator.async_run_in_executor(
            _extract_and_export
        )
        _LOGGER.info(
            "Exported BetonBatterij diagnostics to %s and %s", csv_path, json_path
        )
        return csv_path, json_path


async def async_build_telemetry_snapshot(
    coordinator: BetonBatterijCoordinator,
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
    if coordinator.is_shut_down():
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="entry_not_loaded",
        )
    stats = coordinator.telemetry_store.stats
    telemetry_db = coordinator.telemetry_store.database
    flow_rates_l_min = dict(coordinator.flow_rates_l_min)
    engine_state, episode_bank = capture_engine_snapshot(
        coordinator.engine, include_episode_bank=include_episode_bank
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

    result: dict[str, Any] = await coordinator.async_run_in_executor(
        _extract_and_encode
    )
    return result


__all__ = [
    "async_build_telemetry_snapshot",
    "async_log_activity",
    "async_refresh_14d_eval",
    "async_run_calibration_job",
    "async_run_cold_start_maintenance",
    "async_run_csv_export",
    "async_run_reset",
    "async_run_rollback",
    "format_calibration_activity_message",
]
