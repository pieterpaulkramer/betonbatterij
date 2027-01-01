"""Test-only decoder for `betonbatterij.get_telemetry_snapshot` payloads."""

from __future__ import annotations

import base64
import binascii
import gzip
import json
import sys
import zlib
from array import array
from collections.abc import Mapping
from typing import Any

from custom_components.betonbatterij.telemetry.telemetry_export import (
    TELEMETRY_EPISODE_BANK_ENCODING,
    TELEMETRY_RINGBUFFER_ENCODING,
    TELEMETRY_SNAPSHOT_SCHEMA_VERSION,
)


def _decode_gzip_b64_blob(
    section: Mapping[str, Any],
    *,
    expected_encoding: str,
    label: str,
) -> tuple[bytes, int]:
    """Validates and decompresses a gzip+base64 payload section."""
    if section.get("encoding") != expected_encoding:
        raise ValueError(
            f"Unsupported {label} encoding: {section.get('encoding')!r} "
            f"(expected {expected_encoding!r})"
        )
    b64_str = section.get("data_gzip_b64")
    if not isinstance(b64_str, str):
        raise ValueError(f"{label}.data_gzip_b64 must be an ASCII string")
    try:
        compressed = base64.b64decode(b64_str.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as err:
        raise ValueError(f"Invalid base64 in {label}.data_gzip_b64") from err

    expected_crc = int(section["crc32"]) & 0xFFFFFFFF
    actual_crc = zlib.crc32(compressed) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"CRC32 mismatch on {label}: "
            f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )
    try:
        raw_bytes = gzip.decompress(compressed)
    except (OSError, EOFError, zlib.error) as err:
        raise ValueError(f"Corrupt gzip stream in {label}") from err

    expected_raw_nbytes = int(section["raw_nbytes"])
    if len(raw_bytes) != expected_raw_nbytes:
        raise ValueError(
            f"Decompressed byte length mismatch on {label}: "
            f"expected {expected_raw_nbytes}, got {len(raw_bytes)}"
        )
    return raw_bytes, len(compressed)


def decode_telemetry_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Decodes a `betonbatterij.get_telemetry_snapshot` response to Python data.

    Restores bit-exact 60-column `RingBuffer` lists (`uint32` + IEEE-754
    `float32`, preserving `NaN`) and optional `SeasonalEpisodeBank` dict ready
    to pass directly into `DigitalTwinEngine.from_state_dict(...)` and
    `domain.calibration.pipeline.run_calibration(...)`.

    Args:
        snapshot: Response mapping returned by
            `betonbatterij.get_telemetry_snapshot`.

    Returns:
        Decoded dictionary containing `columns`, `flow_rates_l_min`,
        `engine_state`, `episode_bank`, `ringbuffer_meta`, and metadata.

    Raises:
        ValueError: If schema version, encoding, CRC32, or byte sizes fail.
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError("Telemetry snapshot payload must be a mapping")
    if snapshot.get("schema_version") != TELEMETRY_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported telemetry snapshot schema_version: "
            f"{snapshot.get('schema_version')!r}"
        )

    rb_section = snapshot.get("ringbuffer")
    if not isinstance(rb_section, Mapping):
        raise ValueError("Missing 'ringbuffer' section in telemetry snapshot")

    raw_bytes, compressed_nbytes = _decode_gzip_b64_blob(
        rb_section,
        expected_encoding=TELEMETRY_RINGBUFFER_ENCODING,
        label="ringbuffer",
    )
    int_cols = [str(c) for c in rb_section["int_columns"]]
    float_cols = [str(c) for c in rb_section["float_columns"]]
    row_count = int(rb_section["row_count"])
    if row_count < 0:
        raise ValueError(f"Invalid negative row_count: {row_count}")

    bytes_per_col = row_count * 4
    expected_total = (len(int_cols) + len(float_cols)) * bytes_per_col
    if len(raw_bytes) != expected_total:
        raise ValueError(
            f"Ringbuffer byte size mismatch: expected {expected_total}, "
            f"got {len(raw_bytes)}"
        )

    columns: dict[str, list[float | int]] = {}
    offset = 0
    for col in int_cols:
        arr_i = array("I")
        arr_i.frombytes(raw_bytes[offset : offset + bytes_per_col])
        if sys.byteorder != "little":
            arr_i.byteswap()
        out_i: list[float | int] = list(arr_i)
        columns[col] = out_i
        offset += bytes_per_col

    for col in float_cols:
        arr_f = array("f")
        arr_f.frombytes(raw_bytes[offset : offset + bytes_per_col])
        if sys.byteorder != "little":
            arr_f.byteswap()
        out_f: list[float | int] = list(arr_f)
        columns[col] = out_f
        offset += bytes_per_col

    ep_section = snapshot.get("episode_bank")
    decoded_episode_bank: dict[str, Any] | None = None
    if ep_section is not None:
        if not isinstance(ep_section, Mapping):
            raise ValueError("Invalid 'episode_bank' section in telemetry snapshot")
        ep_raw, _ = _decode_gzip_b64_blob(
            ep_section,
            expected_encoding=TELEMETRY_EPISODE_BANK_ENCODING,
            label="episode_bank",
        )
        try:
            decoded_ep = json.loads(ep_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            raise ValueError("Corrupt JSON in episode_bank payload") from err
        if not isinstance(decoded_ep, dict):
            raise ValueError("Decoded episode_bank payload must be a JSON object")
        decoded_episode_bank = decoded_ep

    return {
        "schema_version": TELEMETRY_SNAPSHOT_SCHEMA_VERSION,
        "integration_version": str(snapshot.get("integration_version", "")),
        "captured_at_utc": int(snapshot.get("captured_at_utc", 0)),
        "filters": dict(snapshot.get("filters") or {}),
        "ringbuffer_meta": {
            "row_count": row_count,
            "total_ringbuffer_rows": int(
                rb_section.get("total_ringbuffer_rows", row_count)
            ),
            "lts_row_count": int(rb_section.get("lts_row_count", 0)),
            "raw_row_count": int(rb_section.get("raw_row_count", 0)),
            "oldest_ts_utc": int(rb_section.get("oldest_ts_utc", 0)),
            "latest_ts_utc": int(rb_section.get("latest_ts_utc", 0)),
            "raw_nbytes": len(raw_bytes),
            "compressed_nbytes": compressed_nbytes,
        },
        "columns": columns,
        "flow_rates_l_min": dict(snapshot.get("flow_rates_l_min") or {}),
        "engine_state": dict(snapshot.get("engine_state") or {}),
        "episode_bank": decoded_episode_bank,
    }
