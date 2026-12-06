"""Layer 1 maintenance jobs extracted from `BetonBatterijCoordinator`.

Owns cold-start backfill (serialized under outermost `_calibration_lock`),
3-phase MAP calibration with direct `inhibit_reason`, 14-day hindcast
evaluation refresh, rollback/reset, and isolated CSV/JSON diagnostics export.
Heavy ringbuffer column extraction, calibration, evaluation, and export run
off the event loop.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from homeassistant.exceptions import ServiceValidationError
from homeassistant.util import dt as dt_util

from ..const import DOMAIN, EXPORT_DIR_DEFAULT, RINGBUFFER_ROWS, STEPS_PER_DAY
from ..domain.contracts import PvGeometry, ZoneEvaluationReport
from ..domain.engine import DigitalTwinEngine
from ..domain.evaluation import SPINUP_48H_STEPS
from ..domain.reporting import (
    TELEMETRY_EPISODE_BANK_ENCODING,
    TELEMETRY_RINGBUFFER_ENCODING,
    TELEMETRY_SNAPSHOT_GZIP_LEVEL,
    TELEMETRY_SNAPSHOT_SCHEMA_VERSION,
    TELEMETRY_TO_REDACT,
    decode_telemetry_snapshot,
    encode_telemetry_snapshot,
)
from .backfill import async_run_cold_start_backfill
from .persistence import capture_engine_snapshot
from .row_utils import apply_engine_outputs_to_row
from .storage_ring import ColumnarRingBuffer

_LOGGER = logging.getLogger(__name__)
_PLAN_DEBOUNCE_S: float = 2.0
_DAYS_LOOKBACK_EXTRA_STEPS: int = 12


class _NoopRingStore:
    async def async_save_dirty(self) -> int:
        return 0


async def _run_executor(
    coordinator: Any,
    func: Callable[..., Any],
    *args: Any,
) -> Any:
    runner = getattr(coordinator, "_run_in_executor", None)
    if callable(runner):
        return await runner(func, *args)
    return await coordinator.hass.async_add_executor_job(func, *args)


def _unpack_eval_reports(
    eval_result: Any,
) -> tuple[ZoneEvaluationReport | None, ZoneEvaluationReport | None]:
    if isinstance(eval_result, Mapping):
        return eval_result.get("wk"), eval_result.get("kt")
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
    return isolated_engine.export_diagnostics(export_dir, columns)


def _bump_and_notify(coordinator: Any, *, replan: bool = False) -> None:
    coordinator.fit_sensor_generation += 1
    if replan and getattr(coordinator, "_is_setup_done", False):
        coordinator._schedule_debounced_plan_tick(
            delay_s=_PLAN_DEBOUNCE_S, bypass_hysteresis=True
        )
    coordinator._notify_listeners()


async def _flush_if_alive(coordinator: Any) -> None:
    if not coordinator._is_shut_down:
        await coordinator.async_flush_storage()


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
    zone_outcomes = (
        ("wk", outcome.get("outcome_wk"), bool(outcome.get("accepted_wk", False))),
        ("kt", outcome.get("outcome_kt"), bool(outcome.get("accepted_kt", False))),
    )
    for zone_label, zone_outcome, fallback_accepted in zone_outcomes:
        if zone_outcome is not None:
            is_accepted = bool(getattr(zone_outcome, "accepted", fallback_accepted))
        else:
            is_accepted = fallback_accepted
        status_nl = "geaccepteerd" if is_accepted else "geweigerd"
        detail: list[str] = []
        holdout_before = getattr(zone_outcome, "holdout_before", None)
        overall_before = getattr(holdout_before, "overall_6h", None)
        j_eval_before_c = getattr(overall_before, "j_eval_c", None)
        holdout_after = getattr(zone_outcome, "holdout_after", None)
        overall_after = getattr(holdout_after, "overall_6h", None)
        j_eval_after_c = getattr(overall_after, "j_eval_c", None)
        if isinstance(j_eval_before_c, (int, float)) and isinstance(
            j_eval_after_c, (int, float)
        ):
            detail.append(
                f"{float(j_eval_before_c):.2f} -> {float(j_eval_after_c):.2f} °C"
            )
        if zone_outcome is not None and not is_accepted:
            rejection_reason = str(getattr(zone_outcome, "reason", "") or "").strip()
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
    coordinator: Any,
    message: str,
    *,
    entity_id: str,
) -> None:
    """Record a concise activity entry in Home Assistant's Logbook."""
    _LOGGER.info("BetonBatterij activity: %s", message)
    services = getattr(coordinator.hass, "services", None)
    if services is None or not hasattr(services, "async_call"):
        return
    has_service = getattr(services, "has_service", None)
    if callable(has_service) and not has_service("logbook", "log"):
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


async def async_run_cold_start_maintenance(coordinator: Any) -> int:
    """Run cold-start backfill under outermost `_calibration_lock`."""
    async with coordinator._calibration_lock:
        if coordinator._is_shut_down or coordinator.ringbuffer.row_count > 0:
            return 0
        now_utc = dt_util.utcnow().timestamp()
        entities = coordinator.entities
        room_sensors = dict(coordinator.room_sensors)
        staging_ring = ColumnarRingBuffer(
            chunk_rows=coordinator.ringbuffer.chunk_rows,
            num_chunks=coordinator.ringbuffer.num_chunks,
        )
        is_real_engine = isinstance(coordinator.engine, DigitalTwinEngine)
        if is_real_engine:
            staging_engine: Any = DigitalTwinEngine(
                flow_rates_l_min=dict(coordinator.flow_rates_l_min),
                latitude_deg=coordinator.engine.latitude_deg,
                longitude_deg=coordinator.engine.longitude_deg,
                pv_peak_kwp=coordinator.engine.pv_peak_kwp,
                pv_tilt_deg=coordinator.engine.pv_tilt_deg,
                pv_azimuth_deg=coordinator.engine.pv_azimuth_deg,
            )
            staging_engine.load_state_dict(coordinator.engine.to_state_dict())
        else:
            staging_engine = coordinator.engine

        backfilled_rows = await async_run_cold_start_backfill(
            hass=coordinator.hass,
            engine=staging_engine,
            ringbuffer=staging_ring,
            ring_store=_NoopRingStore(),  # type: ignore[arg-type]
            now_utc=now_utc,
            entities=entities,
            room_sensors=room_sensors,
        )
        if backfilled_rows <= 0 or coordinator._is_shut_down:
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
                    if is_real_engine:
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

        coordinator.ringbuffer = staging_ring
        coordinator.persistence.ringbuffer = staging_ring
        if hasattr(coordinator.ring_store, "ringbuffer"):
            coordinator.ring_store.ringbuffer = staging_ring
        if is_real_engine:
            coordinator.engine.load_state_dict(staging_engine.to_state_dict())
            coordinator.engine.update_flow_rates(coordinator.flow_rates_l_min)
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
        _bump_and_notify(coordinator)

        await _flush_if_alive(coordinator)
        return backfilled_rows


async def async_refresh_14d_eval(coordinator: Any, *, flush: bool = False) -> None:
    """Refresh 14-day hindcast evaluation reports off the event loop."""
    async with coordinator._calibration_lock:
        if coordinator._is_shut_down or (
            coordinator.ringbuffer.row_count == 0 and not flush
        ):
            return
        if coordinator.ringbuffer.row_count == 0:
            _bump_and_notify(coordinator)
            await _flush_if_alive(coordinator)
            return

        ring_snap = coordinator.ringbuffer.snapshot()
        if hasattr(coordinator.engine, "capture_calibration_context"):
            calibration_context: Mapping[str, Any] | None = (
                coordinator.engine.capture_calibration_context()
            )
        else:
            calibration_context = None
        param_epoch = int(getattr(coordinator.engine, "param_epoch", 0))

        def _extract_and_eval() -> Any:
            columns = ring_snap.get_columns(RINGBUFFER_ROWS)
            return coordinator.engine.compute_14d_evaluation_reports(
                columns, calibration_context
            )

        report_wk, report_kt = _unpack_eval_reports(
            await _run_executor(coordinator, _extract_and_eval)
        )
        if coordinator._is_shut_down:
            return
        if report_wk is not None and report_kt is not None:
            coordinator.engine.apply_14d_evaluation_reports(
                report_wk,
                report_kt,
                expected_param_epoch=param_epoch,
            )
        _bump_and_notify(coordinator)
        if flush:
            await _flush_if_alive(coordinator)


async def async_run_calibration_job(
    coordinator: Any,
    *,
    mode: Literal["manual", "auto_weekly"] = "manual",
    inhibit_reason: str | None = None,
) -> dict[str, Any]:
    """Run 3-phase MAP calibration with direct `inhibit_reason` and epoch check."""
    async with coordinator._calibration_lock:
        if coordinator._is_shut_down:
            return {
                "accepted_wk": False,
                "accepted_kt": False,
                "reason": "Coordinator shut down.",
            }
        if mode == "auto_weekly" and coordinator.ringbuffer.row_count == 0:
            return {
                "accepted_wk": False,
                "accepted_kt": False,
                "reason": "Empty ringbuffer.",
            }
        ring_snap = coordinator.ringbuffer.snapshot()
        calibration_context: dict[str, Any] = (
            coordinator.engine.capture_calibration_context()
        )
        epoch_before = int(getattr(coordinator.engine, "param_epoch", 0))

        start_perf_s = time.perf_counter()
        extra_kwargs: dict[str, Any] = {}
        if inhibit_reason is not None:
            extra_kwargs["inhibit_reason"] = inhibit_reason

        def _extract_and_plan() -> Any:
            columns = ring_snap.get_columns(RINGBUFFER_ROWS)
            return coordinator.engine.compute_calibration_plan(
                columns,
                calibration_context,
                mode,
                **extra_kwargs,
            )

        calibration_result: dict[str, Any] = await _run_executor(
            coordinator, _extract_and_plan
        )
        elapsed_s = time.perf_counter() - start_perf_s
        _LOGGER.info(
            "BetonBatterij %s calibration solver completed in %.2f s",
            mode,
            elapsed_s,
        )

        if coordinator._is_shut_down:
            return {
                "accepted_wk": False,
                "accepted_kt": False,
                "reason": "Coordinator shut down.",
            }

        recent_columns = (
            coordinator.ringbuffer.get_columns(SPINUP_48H_STEPS)
            if calibration_result.get("accepted_any", True)
            else None
        )
        outcome = coordinator.engine.apply_calibration_plan(
            calibration_result, recent_columns
        )

        raw_cop_diag = getattr(coordinator.engine, "cop_diagnostics", None)
        if isinstance(raw_cop_diag, Mapping):
            cop_diag: dict[str, Any] | None = dict(raw_cop_diag)
        else:
            cop_diag = None
        epoch_after = int(getattr(coordinator.engine, "param_epoch", 0))
        accepted_any = bool(outcome.get("accepted_wk") or outcome.get("accepted_kt"))
        _bump_and_notify(
            coordinator, replan=(epoch_after != epoch_before or accepted_any)
        )

        await _flush_if_alive(coordinator)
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
    coordinator: Any,
    *,
    operation: Literal["rollback", "reset"],
) -> bool:
    async with coordinator._calibration_lock:
        if coordinator._is_shut_down:
            return False
        if operation == "rollback" and not coordinator.engine.rollback_parameters(
            columns=None
        ):
            return False
        if operation == "reset":
            coordinator.engine.reset_parameters(columns=None)

        has_rows = coordinator.ringbuffer.row_count > 0
        if has_rows:
            recent_columns = coordinator.ringbuffer.get_columns(SPINUP_48H_STEPS)
            if recent_columns.get("ts_utc"):
                coordinator.engine.replay_48h_from_columns(recent_columns)
            ring_snap: ColumnarRingBuffer | None = coordinator.ringbuffer.snapshot()
        else:
            ring_snap = None
        calibration_context: Mapping[str, Any] = (
            coordinator.engine.capture_calibration_context()
        )
        param_epoch = int(getattr(coordinator.engine, "param_epoch", 0))

        report_wk: ZoneEvaluationReport | None = None
        report_kt: ZoneEvaluationReport | None = None
        if ring_snap is not None:

            def _extract_and_eval() -> Any:
                columns = ring_snap.get_columns(RINGBUFFER_ROWS)
                if not columns.get("ts_utc"):
                    return (None, None)
                return coordinator.engine.compute_14d_evaluation_reports(
                    columns, calibration_context
                )

            report_wk, report_kt = _unpack_eval_reports(
                await _run_executor(coordinator, _extract_and_eval)
            )

        if coordinator._is_shut_down:
            return False
        if report_wk is not None and report_kt is not None:
            coordinator.engine.apply_14d_evaluation_reports(
                report_wk,
                report_kt,
                expected_param_epoch=param_epoch,
            )
        _bump_and_notify(coordinator, replan=True)

        await _flush_if_alive(coordinator)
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


async def async_run_rollback(coordinator: Any) -> bool:
    """Restore previous parameter snapshot with off-loop 14d evaluation."""
    return await _async_param_mutation(coordinator, operation="rollback")


async def async_run_reset(coordinator: Any) -> None:
    """Reset parameters to Day-1 priors with off-loop 14d evaluation."""
    await _async_param_mutation(coordinator, operation="reset")


async def async_run_csv_export(
    coordinator: Any,
    export_dir: str = EXPORT_DIR_DEFAULT,
) -> tuple[str, str]:
    """Snapshot engine & ringbuffer on-loop and export CSV/JSON in executor."""
    ring_snap = coordinator.ringbuffer.snapshot()
    flow_rates_l_min = dict(coordinator.flow_rates_l_min)
    lat_deg = float(getattr(coordinator.engine, "latitude_deg", 0.0))
    lon_deg = float(getattr(coordinator.engine, "longitude_deg", 0.0))
    pv_geometry = coordinator.engine.pv_geometry
    engine_state_snapshot: dict[str, Any] = {
        key: value
        for key, value in coordinator.engine.to_state_dict().items()
        if key != "episode_bank"
    }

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

    csv_path, json_path = await _run_executor(coordinator, _extract_and_export)
    _LOGGER.info("Exported BetonBatterij diagnostics to %s and %s", csv_path, json_path)
    return csv_path, json_path


async def async_build_telemetry_snapshot(
    coordinator: Any,
    *,
    days: int | None = None,
    include_lts: bool = True,
    include_episode_bank: bool = True,
) -> dict[str, Any]:
    """Capture a PII-free, compressed RingBuffer + engine snapshot off-loop.

    Snapshots the columnar ringbuffer and engine state synchronously on the
    event loop, then runs column extraction, LTS detection, redaction, binary
    packing, and gzip compression in the executor.

    Args:
        coordinator: Active `BetonBatterijCoordinator` instance.
        days: Optional trailing day window (`1..RINGBUFFER_DAYS`); `None`
            exports up to the full `RINGBUFFER_ROWS` calibration window.
        include_lts: Whether to keep historical LTS backfill rows.
        include_episode_bank: Whether to include compressed `SeasonalEpisodeBank`.

    Returns:
        Strict JSON-serializable response dictionary for HA service responses.

    Raises:
        ServiceValidationError: If the coordinator is already shut down.
    """
    fetch_rows = (
        RINGBUFFER_ROWS
        if days is None
        else min(
            RINGBUFFER_ROWS, int(days) * STEPS_PER_DAY + _DAYS_LOOKBACK_EXTRA_STEPS
        )
    )
    if getattr(coordinator, "_is_shut_down", False):
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="entry_not_loaded",
        )
    total_ringbuffer_rows = int(coordinator.ringbuffer.row_count)
    ring_snap = coordinator.ringbuffer.snapshot()
    flow_rates_l_min = dict(coordinator.flow_rates_l_min)
    engine_state, episode_bank = capture_engine_snapshot(coordinator.engine)
    captured_at_utc = int(dt_util.utcnow().timestamp())

    if not include_episode_bank:
        episode_bank = None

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

    result: dict[str, Any] = await _run_executor(coordinator, _extract_and_encode)
    return result


__all__ = [
    "TELEMETRY_EPISODE_BANK_ENCODING",
    "TELEMETRY_RINGBUFFER_ENCODING",
    "TELEMETRY_SNAPSHOT_GZIP_LEVEL",
    "TELEMETRY_SNAPSHOT_SCHEMA_VERSION",
    "TELEMETRY_TO_REDACT",
    "async_build_telemetry_snapshot",
    "async_log_activity",
    "async_refresh_14d_eval",
    "async_run_calibration_job",
    "async_run_cold_start_maintenance",
    "async_run_csv_export",
    "async_run_reset",
    "async_run_rollback",
    "decode_telemetry_snapshot",
    "format_calibration_activity_message",
]
