"""Digital Twin maintenance jobs extracted from `BetonBatterijCoordinator`.

Owns cold-start backfill (serialized under outermost `calibration_lock`),
3-phase MAP calibration with direct `inhibit_reason`, 14-day hindcast
evaluation refresh, rollback/reset, and isolated CSV/JSON diagnostics export.
Heavy ringbuffer column extraction, calibration, evaluation, and export run
off the event loop.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from homeassistant.exceptions import ServiceValidationError
from homeassistant.util import dt as dt_util

from ..const import DOMAIN, EXPORT_DIR_DEFAULT, RINGBUFFER_ROWS, STEPS_PER_DAY
from ..domain.contracts import (
    CalibrationZoneOutcome,
    PvGeometry,
    ZoneEvaluationReport,
)
from ..domain.twin.engine import CalibrationPlan, DigitalTwinEngine, Replay48hResult
from ..domain.twin.evaluation import SPINUP_48H_STEPS
from .backfill import async_run_cold_start_backfill
from .persistence import capture_engine_snapshot
from .row_utils import apply_engine_outputs_to_row
from .storage_ring import ColumnarRingBuffer
from .telemetry_export import encode_telemetry_snapshot, export_engine_diagnostics

if TYPE_CHECKING:
    from .coordinator import BetonBatterijCoordinator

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


async def async_run_cold_start_maintenance(
    coordinator: BetonBatterijCoordinator,
) -> int:
    """Run cold-start backfill under outermost `calibration_lock`."""
    async with coordinator.calibration_lock:
        if coordinator.is_shut_down() or coordinator.ringbuffer.row_count > 0:
            return 0
        now_utc = dt_util.utcnow().timestamp()
        entities = coordinator.entities
        room_sensors = dict(coordinator.room_sensors)
        staging_ring = ColumnarRingBuffer(
            chunk_rows=coordinator.ringbuffer.chunk_rows,
            num_chunks=coordinator.ringbuffer.num_chunks,
        )
        staging_engine = DigitalTwinEngine(
            flow_rates_l_min=dict(coordinator.flow_rates_l_min),
            latitude_deg=coordinator.engine.latitude_deg,
            longitude_deg=coordinator.engine.longitude_deg,
            pv_peak_kwp=coordinator.engine.pv_peak_kwp,
            pv_tilt_deg=coordinator.engine.pv_tilt_deg,
            pv_azimuth_deg=coordinator.engine.pv_azimuth_deg,
        )
        initial_state = coordinator.engine.to_state_dict()

        def _init_staging_engine() -> None:
            staging_engine.load_state_dict(initial_state)
            staging_engine.episode_bank.to_dict()

        await coordinator.async_run_in_executor(_init_staging_engine)
        if coordinator.is_shut_down():
            return 0

        backfilled_rows = await async_run_cold_start_backfill(
            hass=coordinator.hass,
            engine=staging_engine,
            ringbuffer=staging_ring,
            ring_store=None,
            now_utc=now_utc,
            entities=entities,
            room_sensors=room_sensors,
        )
        if backfilled_rows <= 0 or coordinator.is_shut_down():
            return 0

        if coordinator.ringbuffer.row_count > 0:
            live_columns = coordinator.ringbuffer.get_columns(RINGBUFFER_ROWS)
            staging_latest_ts_utc = staging_ring.latest_ts_utc
            for row_index, ts_val in enumerate(live_columns.get("ts_utc", ())):
                if int(ts_val) > staging_latest_ts_utc:
                    live_row = {
                        col_name: col_values[row_index]
                        for col_name, col_values in live_columns.items()
                        if row_index < len(col_values)
                    }
                    try:
                        outputs = staging_engine.process_5m_window(live_row)
                        apply_engine_outputs_to_row(
                            live_row, outputs, engine=staging_engine
                        )
                    except Exception as err:
                        _LOGGER.debug(
                            "Skipping live row replay at ts=%d: %s",
                            int(ts_val),
                            err,
                        )
                    staging_ring.append_row(live_row)

        staging_engine.update_flow_rates(coordinator.flow_rates_l_min)
        coordinator.replace_ringbuffer(staging_ring)
        coordinator.replace_engine(staging_engine)
        coordinator.clock_guard.record_bridged_utc(
            staging_ring.latest_ts_utc, time.monotonic()
        )
        tail_columns = staging_ring.get_columns(max_rows=1)
        if tail_columns.get("ts_utc"):
            coordinator.last_raw_row = {
                col_name: col_values[-1]
                for col_name, col_values in tail_columns.items()
                if col_values
            }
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
            coordinator.ringbuffer.row_count == 0 and not flush
        ):
            return
        if coordinator.ringbuffer.row_count == 0:
            coordinator.publish_fit_update()
            if not coordinator.is_shut_down():
                await coordinator.async_flush_storage()
            return

        ring_snap = coordinator.ringbuffer.snapshot()
        calibration_context = coordinator.engine.capture_calibration_context()
        param_epoch = coordinator.engine.param_epoch

        def _extract_and_eval() -> (
            Mapping[str, ZoneEvaluationReport | None]
            | tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None]
        ):
            columns = ring_snap.get_columns(RINGBUFFER_ROWS)
            return coordinator.engine.compute_14d_evaluation_reports(
                columns, calibration_context
            )

        report_wk, report_kt = _unpack_eval_reports(
            await coordinator.async_run_in_executor(_extract_and_eval)
        )
        if coordinator.is_shut_down():
            return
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
            return {
                "accepted_wk": False,
                "accepted_kantoor": False,
                "reason": "Coordinator shut down.",
            }
        if mode == "auto_weekly" and coordinator.ringbuffer.row_count == 0:
            return {
                "accepted_wk": False,
                "accepted_kantoor": False,
                "reason": "Empty ringbuffer.",
            }
        ring_snap = coordinator.ringbuffer.snapshot()
        calibration_context = coordinator.engine.capture_calibration_context()
        epoch_before = coordinator.engine.param_epoch

        start_perf_s = time.perf_counter()
        extra_kwargs: dict[str, Any] = {}
        if inhibit_reason is not None:
            extra_kwargs["inhibit_reason"] = inhibit_reason

        def _extract_and_plan() -> CalibrationPlan:
            columns = ring_snap.get_columns(RINGBUFFER_ROWS)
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
            return {
                "accepted_wk": False,
                "accepted_kantoor": False,
                "reason": "Coordinator shut down.",
            }

        recent_columns = (
            coordinator.ringbuffer.get_columns(SPINUP_48H_STEPS)
            if calibration_result.accepted_any
            else None
        )
        outcome: dict[str, Any] = coordinator.engine.apply_calibration_plan(
            calibration_result, recent_columns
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

        ring_snap: ColumnarRingBuffer | None = (
            coordinator.ringbuffer.snapshot()
            if coordinator.ringbuffer.row_count > 0
            else None
        )
        calibration_context = coordinator.engine.capture_calibration_context()
        param_epoch = coordinator.engine.param_epoch

        replay_48h: Replay48hResult | None = None
        report_wk: ZoneEvaluationReport | None = None
        report_kt: ZoneEvaluationReport | None = None
        if ring_snap is not None:

            def _extract_and_eval() -> tuple[
                Replay48hResult | None,
                Mapping[str, ZoneEvaluationReport | None]
                | tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None],
            ]:
                columns = ring_snap.get_columns(RINGBUFFER_ROWS)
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
            catchup_columns = coordinator.ringbuffer.get_columns(SPINUP_48H_STEPS)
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
    """Snapshot engine & ringbuffer on-loop and export CSV/JSON in executor."""
    async with coordinator.export_lock:
        ring_snap = coordinator.ringbuffer.snapshot()
        flow_rates_l_min = dict(coordinator.flow_rates_l_min)
        lat_deg = coordinator.engine.latitude_deg
        lon_deg = coordinator.engine.longitude_deg
        pv_geometry = coordinator.engine.pv_geometry
        engine_state_snapshot = coordinator.engine.to_state_dict(
            include_episode_bank=False
        )

        def _extract_and_export() -> tuple[str, str]:
            columns = ring_snap.get_columns(RINGBUFFER_ROWS)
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
    """Capture a PII-free, compressed RingBuffer + engine snapshot off-loop."""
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
    total_ringbuffer_rows = coordinator.ringbuffer.row_count
    ring_snap = coordinator.ringbuffer.snapshot()
    flow_rates_l_min = dict(coordinator.flow_rates_l_min)
    engine_state, episode_bank = capture_engine_snapshot(
        coordinator.engine, include_episode_bank=include_episode_bank
    )
    captured_at_utc = int(dt_util.utcnow().timestamp())

    def _extract_and_encode() -> dict[str, Any]:
        columns = ring_snap.get_columns(fetch_rows)
        return encode_telemetry_snapshot(
            columns=columns,
            total_ringbuffer_rows=total_ringbuffer_rows,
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
