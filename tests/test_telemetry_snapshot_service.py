"""Focused unit tests for `betonbatterij.get_telemetry_snapshot` and its codec."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import json
import math
import struct
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import voluptuous as vol
from homeassistant.core import ServiceCall, SupportsResponse
from homeassistant.exceptions import ServiceValidationError

from custom_components.betonbatterij import async_setup, const, services
from custom_components.betonbatterij.domain.calibration import episode_bank
from custom_components.betonbatterij.domain.twin import (
    engine,
    priors,
)
from custom_components.betonbatterij.runtime import coordinator as coord_mod
from custom_components.betonbatterij.runtime import maintenance
from custom_components.betonbatterij.telemetry import telemetry_export
from tests._snapshot_decoder import decode_telemetry_snapshot
from tests.conftest import FakeHass, async_make_coordinator


async def _call_snapshot(hass: FakeHass, data: Mapping[str, Any] | None = None) -> Any:
    reg = hass.services.registered[
        (const.DOMAIN, services.BetonBatterijService.GET_TELEMETRY_SNAPSHOT)
    ]
    validated = reg["schema"](dict(data or {}))
    call = ServiceCall(
        const.DOMAIN,
        services.BetonBatterijService.GET_TELEMETRY_SNAPSHOT,
        validated,
        return_response=True,
    )
    return await reg["handler"](call)


def _make_row(ts_utc: int, *, is_lts: bool = False, idx: int = 0) -> dict[str, Any]:
    row: dict[str, float | int] = {col: 0.0 for col in const.RINGBUFFER_ALL_COLS}
    flags = const.FLAG_VALID_WK | const.FLAG_VALID_KT | const.FLAG_AANWEZIG
    row["ts_utc"] = ts_utc
    row["flags"] = flags | (const.FLAG_LTS_BACKFILL if is_lts else 0)
    row["t_air_wk_c"] = 19.25 + 0.01 * (idx % 50)
    row["t_air_kantoor_c"] = 18.50 + 0.02 * (idx % 30)
    row["t_out_dak_c"] = 5.5 + 0.05 * (idx % 40)
    row["p_prim_th_w"] = 2150.5 if (not is_lts and idx % 6 == 0) else 0.0
    row["p_desk_kt_w"] = float("nan")
    row["t_bg_sup_c"] = float("nan")
    return row


async def _attach_coordinator(hass: FakeHass) -> coord_mod.BetonBatterijCoordinator:
    _, entry, coord = await async_make_coordinator(
        hass, entry_id="snap_entry", start_runtime=False
    )
    hass.config_entries.add(const.DOMAIN, entry)
    return coord


@pytest.mark.anyio
async def test_schema_validation_and_unloaded_or_shutdown_errors() -> None:
    """Validates `days`/booleans/extra keys and translated `entry_not_loaded`."""
    schema = services.GET_TELEMETRY_SNAPSHOT_SCHEMA
    assert schema({}) == {"include_lts": True, "include_episode_bank": True}
    assert schema({"days": 14.0, "include_lts": "false"}) == {
        "days": 14,
        "include_lts": False,
        "include_episode_bank": True,
    }
    assert schema({"days": None})["days"] is None
    for bad in (0, -1, const.RINGBUFFER_DAYS + 1, 14.5, float("nan"), True, "abc"):
        with pytest.raises(vol.Invalid):
            schema({"days": bad})
    with pytest.raises(vol.Invalid):
        schema({"unknown_option": 1})

    hass = FakeHass()
    assert await async_setup(hass, {}) is True
    reg = hass.services.registered[
        (const.DOMAIN, services.BetonBatterijService.GET_TELEMETRY_SNAPSHOT)
    ]
    assert reg["supports_response"] == SupportsResponse.ONLY

    with pytest.raises(ServiceValidationError) as exc1:
        await _call_snapshot(hass)
    assert exc1.value.translation_domain == const.DOMAIN
    assert exc1.value.translation_key == "entry_not_loaded"

    coord = await _attach_coordinator(hass)
    await coord.async_shutdown()
    with pytest.raises(ServiceValidationError) as exc2:
        await _call_snapshot(hass)
    assert exc2.value.translation_key == "entry_not_loaded"


@pytest.mark.anyio
async def test_bit_exact_roundtrip_filters_gaps_and_engine_replay() -> None:
    """Round-trips IEEE-754 float32 + NaN, LTS/days/gap filters, & engine state."""
    hass = FakeHass()
    await async_setup(hass, {})
    coord = await _attach_coordinator(hass)

    # Empty RingBuffer round-trip first.
    empty_resp = await _call_snapshot(hass)
    empty_dec = decode_telemetry_snapshot(
        json.loads(json.dumps(empty_resp, allow_nan=False))
    )
    assert empty_dec["ringbuffer_meta"]["row_count"] == 0
    assert set(empty_dec["columns"]) == set(const.RINGBUFFER_ALL_COLS)
    assert empty_dec["episode_bank"] is not None
    empty_bank = episode_bank.SeasonalEpisodeBank.from_dict(empty_dec["episode_bank"])
    assert empty_bank.get_episodes("wk") == []
    assert empty_bank.get_episodes("kantoor") == []

    # Seed 2 LTS days + 1 raw day + custom params/flows + 1 episode.
    base_ts = 1_795_000_200
    n_lts = 2 * const.STEPS_PER_DAY
    n_raw = const.STEPS_PER_DAY
    total = n_lts + n_raw
    await hass.async_add_executor_job(
        coord.telemetry_store.database.append_rows,
        [
            _make_row(base_ts + i * const.DT_STEP_S, is_lts=(i < n_lts), idx=i)
            for i in range(total)
        ],
    )
    flows = {**const.DEFAULT_FLOW_RATES_L_MIN, "wk": 6.25, "kantoor": 2.75}
    coord._twin.update_flow_rates(flows)
    coord.engine.zone_runtime("wk").set_params(
        dataclasses.replace(
            priors.DAY1_PRIORS_WK, c_floor_wh_k=7123.5, h_loss_w_k=52.25
        )
    )
    ep_cols = await hass.async_add_executor_job(
        coord.telemetry_store.database.get_columns, 20
    )
    seeded_bank = episode_bank.SeasonalEpisodeBank()
    seeded_bank._buckets["wk"]["night"].append(
        episode_bank.StoredEpisode(
            zone="wk",
            regime="night",
            start_ts_utc=int(ep_cols["ts_utc"][4]),
            end_ts_utc=int(ep_cols["ts_utc"][-1]),
            spinup_steps=4,
            window_steps=15,
            quality_score=12.5,
            columns=ep_cols,
            clean_verified=True,
        )
    )
    await coord._twin.persistence.async_save_episode_bank(seeded_bank.to_dict())

    # Full default snapshot: strict JSON + bit-exact float32 & NaN check.
    resp = await _call_snapshot(hass)
    dec = decode_telemetry_snapshot(json.loads(json.dumps(resp, allow_nan=False)))
    assert dec["ringbuffer_meta"]["row_count"] == total
    assert dec["ringbuffer_meta"]["lts_row_count"] == n_lts
    assert dec["ringbuffer_meta"]["raw_row_count"] == n_raw
    expected = await hass.async_add_executor_job(
        coord.telemetry_store.database.get_columns, const.RINGBUFFER_ROWS
    )
    for col in const.RINGBUFFER_INT_COLS:
        assert dec["columns"][col] == expected[col]
    for col in const.RINGBUFFER_FLOAT_COLS:
        for got_v, exp_v in zip(dec["columns"][col], expected[col], strict=True):
            if math.isnan(exp_v):
                assert math.isnan(got_v)
            else:
                assert struct.pack("<f", got_v) == struct.pack("<f", exp_v)

    # Replay directly into a fresh DigitalTwinEngine + SeasonalEpisodeBank.
    replayed = engine.DigitalTwinEngine.from_state_dict(
        dec["engine_state"],
        flow_rates_l_min=dec["flow_rates_l_min"],
    )
    replayed_bank = episode_bank.SeasonalEpisodeBank.from_dict(dec["episode_bank"])
    assert (
        replayed.get_zone_snapshot("wk").params
        == coord.engine.zone_runtime("wk").params
    )
    assert replayed.to_state_dict()["hydraulics"]["flow_rates_l_min"][
        "wk"
    ] == pytest.approx(6.25)
    assert (
        sum(1 for ep in replayed_bank.get_episodes("wk") if ep.regime == "night") == 1
    )

    # Filter permutations: include_lts=False, days=2, include_episode_bank=False.
    dec_raw = decode_telemetry_snapshot(
        await _call_snapshot(hass, {"include_lts": False})
    )
    assert dec_raw["ringbuffer_meta"]["row_count"] == n_raw
    assert dec_raw["ringbuffer_meta"]["lts_row_count"] == 0

    dec_2d = decode_telemetry_snapshot(
        await _call_snapshot(hass, {"days": 2, "include_episode_bank": False})
    )
    assert dec_2d["ringbuffer_meta"]["row_count"] == 2 * const.STEPS_PER_DAY
    assert dec_2d["episode_bank"] is None

    # Wall-clock gap: 10 rows 5 days later -> `days=1` returns only those 10 rows.
    gap_base = base_ts + total * const.DT_STEP_S + 5 * 86_400
    await hass.async_add_executor_job(
        coord.telemetry_store.database.append_rows,
        [_make_row(gap_base + g * const.DT_STEP_S, idx=g) for g in range(10)],
    )
    dec_gap = decode_telemetry_snapshot(
        await _call_snapshot(hass, {"days": 1, "include_episode_bank": False})
    )
    assert dec_gap["ringbuffer_meta"]["row_count"] == 10
    assert dec_gap["ringbuffer_meta"]["oldest_ts_utc"] == gap_base


@pytest.mark.anyio
async def test_lock_released_during_executor_pii_redaction_and_corruption_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies lock release in executor, PII redaction, and CRC32 guards."""
    hass = FakeHass(use_thread_executor=True)
    await async_setup(hass, {})
    coord = await _attach_coordinator(hass)
    await coord.telemetry_store.async_append_row(_make_row(1_795_000_200, idx=1))

    # Gate inside `maintenance.encode_telemetry_snapshot` so single-hop
    # `_extract_and_encode` finishes reading row 1 from SQLite and pauses
    # during encoding while row 2 is appended concurrently.
    entered = threading.Event()
    release = threading.Event()
    orig_encode = telemetry_export.encode_telemetry_snapshot

    def _gated_encode(*args: Any, **kwargs: Any) -> dict[str, Any]:
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(maintenance, "encode_telemetry_snapshot", _gated_encode)

    task = asyncio.create_task(_call_snapshot(hass))
    try:
        assert await asyncio.get_running_loop().run_in_executor(None, entered.wait, 5.0)
        # Concurrent write during executor encoding must not block or leak.
        await asyncio.wait_for(
            coord.telemetry_store.async_append_row(_make_row(1_795_000_500, idx=2)),
            timeout=5.0,
        )
        release.set()
        resp = await asyncio.wait_for(task, timeout=5.0)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    assert resp["ringbuffer"]["row_count"] == 1
    assert coord.telemetry_store.row_count == 2

    # PII redaction across engine_state and compressed episode_bank.
    secrets = ("51.987654", "sensor.private_temp", "schedule.private_work", "uid_99")
    encoded = telemetry_export.encode_telemetry_snapshot(
        columns={
            col: (
                [1_795_000_200] if col == "ts_utc" else [0] if col == "flags" else [1.0]
            )
            for col in const.RINGBUFFER_ALL_COLS
        },
        total_ringbuffer_rows=1,
        flow_rates_l_min=const.DEFAULT_FLOW_RATES_L_MIN,
        engine_state={
            "latitude": secrets[0],
            "nested": {"entity_id": secrets[1], "schedule_entity_id": secrets[2]},
        },
        episode_bank={"buckets": {"wk": {"night": [{"unique_id": secrets[3]}]}}},
        captured_at_utc=1_795_000_500,
    )
    decoded = decode_telemetry_snapshot(encoded)
    combined = json.dumps(encoded, allow_nan=False) + json.dumps(
        decoded, allow_nan=False
    )
    for secret in secrets:
        assert secret not in combined

    # Corruption guards.
    with pytest.raises(ValueError, match="schema_version"):
        decode_telemetry_snapshot({**encoded, "schema_version": 99})
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        decode_telemetry_snapshot(
            {
                **encoded,
                "ringbuffer": {
                    **encoded["ringbuffer"],
                    "crc32": int(encoded["ringbuffer"]["crc32"]) ^ 1,
                },
            }
        )
    with pytest.raises(ValueError, match="CRC32 mismatch on episode_bank"):
        decode_telemetry_snapshot(
            {
                **encoded,
                "episode_bank": {
                    **encoded["episode_bank"],
                    "crc32": int(encoded["episode_bank"]["crc32"]) ^ 1,
                },
            }
        )


def test_services_yaml_translations_and_config_schema_declaration() -> None:
    """Verifies Hassfest `services.yaml`, translations, & top-level `CONFIG_SCHEMA`."""
    repo_root = Path(__file__).resolve().parents[1]
    pkg_dir = repo_root / "custom_components" / "betonbatterij"
    yaml_text = (pkg_dir / "services.yaml").read_text(encoding="utf-8")
    assert all(
        not line.strip().startswith(("name:", "description:"))
        for line in yaml_text.splitlines()
    )
    for token in (
        "get_telemetry_snapshot:",
        "days:",
        "include_lts:",
        "include_episode_bank:",
    ):
        assert token in yaml_text

    strings_data = json.loads((pkg_dir / "strings.json").read_text(encoding="utf-8"))
    assert set(strings_data["services"]["get_telemetry_snapshot"]["fields"]) == {
        "days",
        "include_lts",
        "include_episode_bank",
    }
    assert strings_data["exceptions"]["entry_not_loaded"]["message"]

    init_tree = ast.parse((pkg_dir / "__init__.py").read_text(encoding="utf-8"))
    top_level_assigned = {
        target.id
        for stmt in init_tree.body
        if isinstance(stmt, ast.Assign)
        for target in stmt.targets
        if isinstance(target, ast.Name)
    } | {
        stmt.target.id
        for stmt in init_tree.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }
    assert "CONFIG_SCHEMA" in top_level_assigned
