"""Focused unit tests for `betonbatterij.get_telemetry_snapshot` and its codec."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import math
import struct
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import voluptuous as vol

from custom_components.betonbatterij import async_setup, const, services
from custom_components.betonbatterij.domain import (
    calibration,
    engine,
    priors,
    reporting,
)
from custom_components.betonbatterij.ha_bridge import _ha_compat as ha
from custom_components.betonbatterij.ha_bridge import coordinator as coord_mod


class _MinimalHass:
    """Minimal HomeAssistant double for registering and calling the action."""

    def __init__(self, *, gated_executor: bool = False) -> None:
        self.handlers: dict[tuple[str, str], dict[str, Any]] = {}
        self.loaded_entries: list[Any] = []
        self.config = SimpleNamespace(
            latitude=51.4, longitude=5.5, time_zone="Europe/Amsterdam", components=set()
        )
        self.services = SimpleNamespace(
            has_service=lambda d, s: (d, s) in self.handlers,
            async_register=self._register,
        )
        self.config_entries = SimpleNamespace(
            async_loaded_entries=lambda _d: list(self.loaded_entries)
        )
        self._gated = gated_executor
        self.job_started = threading.Event()
        self.allow_finish = threading.Event()

    def _register(
        self,
        domain: str,
        service: str,
        handler: Callable[..., Any],
        schema: Any = None,
        supports_response: Any = None,
        **_kwargs: Any,
    ) -> None:
        self.handlers[(domain, service)] = {
            "handler": handler,
            "schema": schema,
            "supports_response": supports_response,
        }

    async def call_snapshot(self, data: Mapping[str, Any] | None = None) -> Any:
        reg = self.handlers[
            (const.DOMAIN, services.BetonBatterijService.GET_TELEMETRY_SNAPSHOT)
        ]
        validated = reg["schema"](dict(data or {}))
        call = ha.ServiceCall(
            const.DOMAIN,
            services.BetonBatterijService.GET_TELEMETRY_SNAPSHOT,
            validated,
            return_response=True,
        )
        return await reg["handler"](call)

    async def async_add_executor_job(self, func: Callable[..., Any], *args: Any) -> Any:
        if not self._gated:
            return func(*args)

        def _wrapped() -> Any:
            self.job_started.set()
            assert self.allow_finish.wait(timeout=5.0)
            return func(*args)

        return await asyncio.get_running_loop().run_in_executor(None, _wrapped)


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


def _attach_coordinator(hass: _MinimalHass) -> coord_mod.BetonBatterijCoordinator:
    entry = ha.ConfigEntry(entry_id="snap_entry", domain=const.DOMAIN, options={})
    coord = coord_mod.BetonBatterijCoordinator(hass, entry)  # type: ignore[arg-type]
    entry.runtime_data = coord
    hass.loaded_entries = [entry]
    return coord


def test_schema_validation_and_unloaded_or_shutdown_errors() -> None:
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

    async def _run() -> None:
        hass = _MinimalHass()
        assert await async_setup(hass, {}) is True  # type: ignore[arg-type]
        reg = hass.handlers[
            (const.DOMAIN, services.BetonBatterijService.GET_TELEMETRY_SNAPSHOT)
        ]
        assert reg["supports_response"] == ha.SupportsResponse.ONLY

        with pytest.raises(ha.ServiceValidationError) as exc1:
            await hass.call_snapshot()
        assert exc1.value.translation_domain == const.DOMAIN
        assert exc1.value.translation_key == "entry_not_loaded"

        coord = _attach_coordinator(hass)
        await coord.async_shutdown()
        with pytest.raises(ha.ServiceValidationError) as exc2:
            await hass.call_snapshot()
        assert exc2.value.translation_key == "entry_not_loaded"

    asyncio.run(_run())


def test_bit_exact_roundtrip_filters_gaps_and_engine_replay() -> None:
    """Round-trips IEEE-754 float32 + NaN, LTS/days/gap filters, & engine state."""

    async def _run() -> None:
        hass = _MinimalHass()
        await async_setup(hass, {})  # type: ignore[arg-type]
        coord = _attach_coordinator(hass)

        # Empty RingBuffer round-trip first.
        empty_resp = await hass.call_snapshot()
        empty_dec = reporting.decode_telemetry_snapshot(
            json.loads(json.dumps(empty_resp, allow_nan=False))
        )
        assert empty_dec["ringbuffer_meta"]["row_count"] == 0
        assert set(empty_dec["columns"]) == set(const.RINGBUFFER_ALL_COLS)

        # Seed 2 LTS days + 1 raw day + custom params/flows + 1 episode.
        base_ts = 1_795_000_200
        n_lts = 2 * const.STEPS_PER_DAY
        n_raw = const.STEPS_PER_DAY
        total = n_lts + n_raw
        for i in range(total):
            coord.ringbuffer.append_row(
                _make_row(base_ts + i * const.DT_STEP_S, is_lts=(i < n_lts), idx=i)
            )
        flows = {**const.DEFAULT_FLOW_RATES_L_MIN, "wk": 6.25, "kantoor": 2.75}
        coord.flow_rates_l_min = dict(flows)
        coord.engine.update_flow_rates(flows)
        coord.engine._params_wk = dataclasses.replace(
            priors.DAY1_PRIORS_WK, c_floor_wh_k=7123.5, h_loss_w_k=52.25
        )
        ep_cols = coord.ringbuffer.get_columns(20)
        coord.engine.episode_bank._buckets["wk"]["night"].append(
            calibration.StoredEpisode(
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
        coord.engine.episode_bank._cached_dict = None

        # Full default snapshot: strict JSON + bit-exact float32 & NaN check.
        resp = await hass.call_snapshot()
        dec = reporting.decode_telemetry_snapshot(
            json.loads(json.dumps(resp, allow_nan=False))
        )
        assert dec["ringbuffer_meta"]["row_count"] == total
        assert dec["ringbuffer_meta"]["lts_row_count"] == n_lts
        assert dec["ringbuffer_meta"]["raw_row_count"] == n_raw
        expected = coord.ringbuffer.get_columns(const.RINGBUFFER_ROWS)
        for col in const.RINGBUFFER_INT_COLS:
            assert dec["columns"][col] == expected[col]
        for col in const.RINGBUFFER_FLOAT_COLS:
            for got_v, exp_v in zip(dec["columns"][col], expected[col], strict=True):
                if math.isnan(exp_v):
                    assert math.isnan(got_v)
                else:
                    assert struct.pack("<f", got_v) == struct.pack("<f", exp_v)

        # Replay directly into a fresh DigitalTwinEngine.
        replayed = engine.DigitalTwinEngine(flow_rates_l_min=dec["flow_rates_l_min"])
        replayed.load_state_dict(
            {**dec["engine_state"], "episode_bank": dec["episode_bank"]}
        )
        assert replayed.get_zone_snapshot("wk").params == coord.engine._params_wk
        assert replayed.to_state_dict()["flow_rates_l_min"]["wk"] == pytest.approx(6.25)
        assert len(replayed.episode_bank.get_episodes("wk", "night")) == 1

        # Filter permutations: include_lts=False, days=2, include_episode_bank=False.
        dec_raw = reporting.decode_telemetry_snapshot(
            await hass.call_snapshot({"include_lts": False})
        )
        assert dec_raw["ringbuffer_meta"]["row_count"] == n_raw
        assert dec_raw["ringbuffer_meta"]["lts_row_count"] == 0

        dec_2d = reporting.decode_telemetry_snapshot(
            await hass.call_snapshot({"days": 2, "include_episode_bank": False})
        )
        assert dec_2d["ringbuffer_meta"]["row_count"] == 2 * const.STEPS_PER_DAY
        assert dec_2d["episode_bank"] is None

        # Wall-clock gap: 10 rows 5 days later -> `days=1` returns only those 10 rows.
        gap_base = base_ts + total * const.DT_STEP_S + 5 * 86_400
        for g in range(10):
            coord.ringbuffer.append_row(
                _make_row(gap_base + g * const.DT_STEP_S, idx=g)
            )
        dec_gap = reporting.decode_telemetry_snapshot(
            await hass.call_snapshot({"days": 1, "include_episode_bank": False})
        )
        assert dec_gap["ringbuffer_meta"]["row_count"] == 10
        assert dec_gap["ringbuffer_meta"]["oldest_ts_utc"] == gap_base

    asyncio.run(_run())


def test_lock_released_during_executor_pii_redaction_and_corruption_guards() -> None:
    """Verifies lock release in executor, PII redaction, and CRC32 guards."""

    async def _run() -> None:
        hass = _MinimalHass(gated_executor=True)
        await async_setup(hass, {})  # type: ignore[arg-type]
        coord = _attach_coordinator(hass)
        coord.ringbuffer.append_row(_make_row(1_795_000_200, idx=1))

        task = asyncio.create_task(hass.call_snapshot())
        assert await asyncio.get_running_loop().run_in_executor(
            None, hass.job_started.wait, 5.0
        )
        locked_in_exec = coord._processing_lock.locked()
        hass.allow_finish.set()
        resp = await asyncio.wait_for(task, timeout=5.0)
        assert locked_in_exec is False
        assert resp["ringbuffer"]["row_count"] == 1

    asyncio.run(_run())

    # PII redaction across engine_state and compressed episode_bank.
    secrets = ("51.987654", "sensor.private_temp", "schedule.private_work", "uid_99")
    encoded = reporting.encode_telemetry_snapshot(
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
    decoded = reporting.decode_telemetry_snapshot(encoded)
    combined = json.dumps(encoded, allow_nan=False) + json.dumps(
        decoded, allow_nan=False
    )
    for secret in secrets:
        assert secret not in combined

    # Corruption guards.
    with pytest.raises(ValueError, match="schema_version"):
        reporting.decode_telemetry_snapshot({**encoded, "schema_version": 99})
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        reporting.decode_telemetry_snapshot(
            {
                **encoded,
                "ringbuffer": {
                    **encoded["ringbuffer"],
                    "crc32": int(encoded["ringbuffer"]["crc32"]) ^ 1,
                },
            }
        )
    with pytest.raises(ValueError, match="CRC32 mismatch on episode_bank"):
        reporting.decode_telemetry_snapshot(
            {
                **encoded,
                "episode_bank": {
                    **encoded["episode_bank"],
                    "crc32": int(encoded["episode_bank"]["crc32"]) ^ 1,
                },
            }
        )


def test_services_yaml_translations_and_offline_domain_import() -> None:
    """Verifies Hassfest `services.yaml`/translation parity & offline import."""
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

    for fname in ("strings.json", "translations/en.json", "translations/nl.json"):
        data = json.loads((pkg_dir / fname).read_text(encoding="utf-8"))
        assert set(data["services"]["get_telemetry_snapshot"]["fields"]) == {
            "days",
            "include_lts",
            "include_episode_bank",
        }
        assert data["exceptions"]["entry_not_loaded"]["message"]

    # Hassfest config_schema rule: CONFIG_SCHEMA must be a top-level assignment.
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

    # Pure-Python domain import without Home Assistant installed.
    script = (
        "import sys\n"
        "class _BlockHA:\n"
        "    def find_spec(self, n, p=None, t=None):\n"
        "        if n == 'homeassistant' or n.startswith('homeassistant.'):\n"
        "            raise ModuleNotFoundError(name=n)\n"
        "sys.meta_path.insert(0, _BlockHA())\n"
        "from custom_components.betonbatterij.domain import engine, reporting\n"
        "assert callable(reporting.decode_telemetry_snapshot)\n"
        "assert engine.DigitalTwinEngine\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
