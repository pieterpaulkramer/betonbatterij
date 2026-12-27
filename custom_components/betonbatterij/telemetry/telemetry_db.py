"""SQLite 90-day 5-minute telemetry storage (`/config/betonbatterij.db`).

Dedicated stdlib `sqlite3` database serving as the single source of truth for
BetonBatterij's 60-column 5-minute telemetry (zero external packages, zero
top-level `homeassistant.*` imports, zero duplicate in-memory row buffer).

File-backed databases use short-lived connections per executor operation
(`busy_timeout=5000`, `journal_mode=WAL`, `synchronous=NORMAL`,
`temp_store=MEMORY`) so external SQLite Web edits (followed by reload),
`VACUUM`, and Home Assistant backups never hit stale handles or lock
contention. Reads run without holding the in-process write lock.
"""

from __future__ import annotations

import functools
import logging
import math
import sqlite3
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..const import (
    RINGBUFFER_ALL_COLS,
    RINGBUFFER_FLOAT_COLS,
    RINGBUFFER_INT_COLS,
    RINGBUFFER_ROWS,
    TELEMETRY_DB_TABLE,
    TELEMETRY_RETENTION_DAYS,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)

_BUSY_TIMEOUT_MS: int = 5000
_SQLITE_CONNECT_TIMEOUT_S: float = 5.0
_SECONDS_PER_DAY: int = 86_400
_CORRUPT_SQLITE_CODES: frozenset[int] = frozenset(
    {sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB}
)

_SELECT_COLS_SQL: str = ", ".join(RINGBUFFER_ALL_COLS)
_PLACEHOLDERS_SQL: str = ", ".join("?" for _ in RINGBUFFER_ALL_COLS)
_CREATE_TABLE_SQL: str = (
    f"CREATE TABLE IF NOT EXISTS {TELEMETRY_DB_TABLE} ("
    "ts_utc INTEGER PRIMARY KEY, "
    "flags INTEGER NOT NULL DEFAULT 0, "
    + ", ".join(f"{col} REAL" for col in RINGBUFFER_FLOAT_COLS)
    + ")"
)
_INSERT_REPLACE_SQL: str = (
    f"INSERT OR REPLACE INTO {TELEMETRY_DB_TABLE} "
    f"({_SELECT_COLS_SQL}) VALUES ({_PLACEHOLDERS_SQL})"
)
_STATS_SQL: str = (
    f"SELECT COUNT(*), COALESCE(MIN(ts_utc), 0), COALESCE(MAX(ts_utc), 0) "
    f"FROM {TELEMETRY_DB_TABLE}"
)
_LATEST_ROW_SQL: str = (
    f"SELECT {_SELECT_COLS_SQL} FROM {TELEMETRY_DB_TABLE} ORDER BY ts_utc DESC LIMIT 1"
)
_DELETE_OLDER_SQL: str = f"DELETE FROM {TELEMETRY_DB_TABLE} WHERE ts_utc < ?"

__all__ = [
    "HATelemetryStore",
    "TelemetryDatabase",
    "TelemetryStats",
    "TelemetryStorageError",
]


class TelemetryStorageError(Exception):
    """Raised when the SQLite telemetry backend fails an operation."""


class _DatabaseCorruptError(TelemetryStorageError):
    """Internal marker for failed `PRAGMA quick_check` integrity checks."""


@dataclass(frozen=True, slots=True)
class TelemetryStats:
    """Lightweight cached metadata for the SQLite telemetry table."""

    row_count: int = 0
    oldest_ts_utc: int = 0
    latest_ts_utc: int = 0


def _is_corrupt_sqlite_error(err: sqlite3.DatabaseError) -> bool:
    """Return True only when SQLite reported structural DB corruption."""
    errcode = getattr(err, "sqlite_errorcode", None)
    if not isinstance(errcode, int):
        return False
    return (errcode & 0xFF) in _CORRUPT_SQLITE_CODES


def _coerce_ts_utc(val: object) -> int | None:
    """Validate positive uint32 UTC epoch timestamp without wrap-around."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        ival = int(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return ival if 0 < ival <= 0xFFFFFFFF else None


def _coerce_uint32(val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return 0
    if isinstance(val, float) and not math.isfinite(val):
        return 0
    try:
        ival = int(val)
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, ival) & 0xFFFFFFFF


def _coerce_real_or_null(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return fval if math.isfinite(fval) else None


def _decode_int_cell(val: object) -> int:
    """Decode an SQLite integer cell safely, tolerating `NULL` or empty text."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return 0
    if isinstance(val, int):
        return val
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError):
        return 0
    return int(fval) if math.isfinite(fval) else 0


def _decode_float_cell(val: object) -> float:
    """Decode an SQLite real cell safely, mapping `NULL`/empty text to `NaN`."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return math.nan
    if isinstance(val, float):
        return val if math.isfinite(val) else math.nan
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return fval if math.isfinite(fval) else math.nan


def _row_to_params(
    row: Mapping[str, float | int | None],
) -> tuple[int | float | None, ...] | None:
    ts_utc = _coerce_ts_utc(row.get("ts_utc"))
    if ts_utc is None:
        return None
    flags = _coerce_uint32(row.get("flags", 0))
    return (
        ts_utc,
        flags,
        *(_coerce_real_or_null(row.get(col)) for col in RINGBUFFER_FLOAT_COLS),
    )


def _tuple_to_row_dict(raw_row: tuple[object, ...]) -> dict[str, float | int]:
    n_int = len(RINGBUFFER_INT_COLS)
    result: dict[str, float | int] = {
        col: _decode_int_cell(raw_row[idx])
        for idx, col in enumerate(RINGBUFFER_INT_COLS)
    }
    for offset, col in enumerate(RINGBUFFER_FLOAT_COLS):
        result[col] = _decode_float_cell(raw_row[n_int + offset])
    return result


def _empty_columns() -> dict[str, list[float | int]]:
    return {col: [] for col in RINGBUFFER_ALL_COLS}


class TelemetryDatabase:
    """Synchronous stdlib `sqlite3` storage for 90-day 5-minute telemetry.

    All disk/SQLite methods are synchronous and must be invoked off the Home
    Assistant event loop (directly in offline tests or via `HATelemetryStore`).
    Cached summary properties (`row_count`, `oldest_ts_utc`, `latest_ts_utc`,
    `stats`, `db_path`) are safe to read on the event loop in O(1).
    """

    def __init__(self, db_path: Path | str) -> None:
        """Initialize the telemetry database handle without opening disk I/O."""
        self._db_path: Path = Path(db_path)
        self._lock = threading.Lock()
        self._initialized: bool = False
        self._stats: TelemetryStats = TelemetryStats()

    @property
    def db_path(self) -> Path:
        """Filesystem path of the SQLite database."""
        return self._db_path

    @property
    def stats(self) -> TelemetryStats:
        """Most recently observed `TelemetryStats` snapshot (O(1), non-blocking)."""
        return self._stats

    @property
    def row_count(self) -> int:
        """Cached number of telemetry rows stored in SQLite."""
        return self._stats.row_count

    @property
    def oldest_ts_utc(self) -> int:
        """Cached earliest UTC epoch timestamp stored in SQLite, or `0`."""
        return self._stats.oldest_ts_utc

    @property
    def latest_ts_utc(self) -> int:
        """Cached latest UTC epoch timestamp stored in SQLite, or `0`."""
        return self._stats.latest_ts_utc

    def _configure_connection(
        self, conn: sqlite3.Connection, *, enable_wal: bool
    ) -> None:
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        if enable_wal:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")

    @contextmanager
    def _open_write_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection for writes/init (caller holds `self._lock`)."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=_SQLITE_CONNECT_TIMEOUT_S,
        )
        try:
            self._configure_connection(conn, enable_wal=True)
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _open_read_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a short-lived read connection without holding `_lock`."""
        with self._lock:
            self._ensure_initialized_locked()
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=_SQLITE_CONNECT_TIMEOUT_S,
        )
        try:
            self._configure_connection(conn, enable_wal=False)
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _read_stats(conn: sqlite3.Connection) -> TelemetryStats:
        row = conn.execute(_STATS_SQL).fetchone()
        if row is None:
            return TelemetryStats()
        return TelemetryStats(
            row_count=_decode_int_cell(row[0]),
            oldest_ts_utc=_decode_int_cell(row[1]),
            latest_ts_utc=_decode_int_cell(row[2]),
        )

    def _quarantine_corrupt_files(self) -> None:
        stamp = int(time.time())
        # Move journal/WAL sidecars before the main database file so a fresh DB
        # is never created next to stale WALs.
        candidates = (
            self._db_path.with_name(f"{self._db_path.name}-wal"),
            self._db_path.with_name(f"{self._db_path.name}-shm"),
            self._db_path.with_name(f"{self._db_path.name}-journal"),
            self._db_path,
        )
        for candidate in candidates:
            if not candidate.exists():
                continue
            target = candidate.with_name(f"{candidate.name}.corrupt.{stamp}")
            suffix = 1
            while target.exists():
                target = candidate.with_name(
                    f"{candidate.name}.corrupt.{stamp}.{suffix}"
                )
                suffix += 1
            candidate.replace(target)

    def _init_schema_locked(
        self,
    ) -> tuple[TelemetryStats, dict[str, float | int] | None]:
        with self._open_write_conn() as conn:
            check_row = conn.execute("PRAGMA quick_check").fetchone()
            if check_row is None or str(check_row[0]).lower() != "ok":
                raise _DatabaseCorruptError(f"SQLite quick_check failed: {check_row!r}")

            with conn:
                conn.execute(_CREATE_TABLE_SQL)
                existing_cols = {
                    str(info[1]).lower()
                    for info in conn.execute(
                        f"PRAGMA table_info({TELEMETRY_DB_TABLE})"
                    ).fetchall()
                }
                for col in RINGBUFFER_INT_COLS:
                    if col.lower() not in existing_cols:
                        conn.execute(
                            f"ALTER TABLE {TELEMETRY_DB_TABLE} "
                            f"ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0"
                        )
                for col in RINGBUFFER_FLOAT_COLS:
                    if col.lower() not in existing_cols:
                        conn.execute(
                            f"ALTER TABLE {TELEMETRY_DB_TABLE} ADD COLUMN {col} REAL"
                        )

            stats = self._read_stats(conn)
            raw_latest = conn.execute(_LATEST_ROW_SQL).fetchone()
            latest_row = _tuple_to_row_dict(raw_latest) if raw_latest else None

        self._stats = stats
        self._initialized = True
        return stats, latest_row

    def _ensure_initialized_locked(self) -> None:
        if not self._initialized:
            self._initialize_locked()

    def _initialize_locked(
        self,
    ) -> tuple[TelemetryStats, dict[str, float | int] | None]:
        try:
            return self._init_schema_locked()
        except (_DatabaseCorruptError, sqlite3.DatabaseError) as err:
            if isinstance(err, sqlite3.DatabaseError) and not _is_corrupt_sqlite_error(
                err
            ):
                raise
            _LOGGER.warning(
                "Corrupt BetonBatterij telemetry database %s (%s); quarantining "
                "and recreating a fresh database.",
                self._db_path,
                err,
            )
            self._quarantine_corrupt_files()
            return self._init_schema_locked()

    def initialize(self) -> tuple[TelemetryStats, dict[str, float | int] | None]:
        """Validate/create schema, evolve missing columns, and read startup stats."""
        try:
            with self._lock:
                return self._initialize_locked()
        except sqlite3.Error as err:
            raise TelemetryStorageError(str(err)) from err

    def append_row(self, row: Mapping[str, float | int | None]) -> TelemetryStats:
        """Upsert one 5-minute row (`INSERT OR REPLACE`) and refresh cached stats."""
        params = _row_to_params(row)
        if params is None:
            return self._stats
        try:
            with self._lock:
                self._ensure_initialized_locked()
                with self._open_write_conn() as conn:
                    with conn:
                        conn.execute(_INSERT_REPLACE_SQL, params)
                    stats = self._read_stats(conn)
                self._stats = stats
                return stats
        except sqlite3.Error as err:
            raise TelemetryStorageError(str(err)) from err

    def append_rows(
        self,
        rows: Sequence[Mapping[str, float | int | None]],
    ) -> int:
        """Bulk-upsert multiple 5-minute rows inside one SQLite transaction."""
        param_rows = [
            params for row in rows if (params := _row_to_params(row)) is not None
        ]
        if not param_rows:
            return 0

        try:
            with self._lock:
                self._ensure_initialized_locked()
                with self._open_write_conn() as conn:
                    before_changes = conn.total_changes
                    with conn:
                        conn.executemany(_INSERT_REPLACE_SQL, param_rows)
                    affected = conn.total_changes - before_changes
                    self._stats = self._read_stats(conn)
                return max(0, int(affected))
        except sqlite3.Error as err:
            raise TelemetryStorageError(str(err)) from err

    def get_columns(
        self,
        max_rows: int = RINGBUFFER_ROWS,
        *,
        max_ts_utc: int | None = None,
        min_ts_utc: int | None = None,
    ) -> dict[str, list[float | int]]:
        """Read up to `max_rows` rows ordered chronologically oldest -> newest.

        SQL `NULL` (or empty/non-numeric text) in float columns decodes to
        `math.nan`, preserving exact compatibility with `domain/twin/*` and
        `telemetry_export.py`.
        """
        if max_rows <= 0:
            return _empty_columns()

        conditions: list[str] = []
        params: list[int] = []
        if min_ts_utc is not None:
            conditions.append("ts_utc >= ?")
            params.append(int(min_ts_utc))
        if max_ts_utc is not None:
            conditions.append("ts_utc <= ?")
            params.append(int(max_ts_utc))
        where_sql = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = (
            f"SELECT {_SELECT_COLS_SQL} FROM {TELEMETRY_DB_TABLE}"
            f"{where_sql} ORDER BY ts_utc DESC LIMIT ?"
        )
        params.append(int(max_rows))

        try:
            with self._open_read_conn() as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error as err:
            raise TelemetryStorageError(str(err)) from err

        if not rows:
            return _empty_columns()

        rows.reverse()
        n_int = len(RINGBUFFER_INT_COLS)
        result: dict[str, list[float | int]] = {
            col: [_decode_int_cell(r[idx]) for r in rows]
            for idx, col in enumerate(RINGBUFFER_INT_COLS)
        }
        for offset, col in enumerate(RINGBUFFER_FLOAT_COLS):
            idx = n_int + offset
            result[col] = [_decode_float_cell(r[idx]) for r in rows]
        return result

    def prune_old_rows(self, retention_days: int = TELEMETRY_RETENTION_DAYS) -> int:
        """Delete rows older than `retention_days` before the newest stored row."""
        if retention_days <= 0:
            raise ValueError("retention_days must be positive")
        try:
            with self._lock:
                self._ensure_initialized_locked()
                with self._open_write_conn() as conn:
                    stats = self._read_stats(conn)
                    cutoff_ts_utc = (
                        stats.latest_ts_utc - retention_days * _SECONDS_PER_DAY
                    )
                    if stats.latest_ts_utc <= 0 or cutoff_ts_utc <= 0:
                        self._stats = stats
                        return 0
                    with conn:
                        cur = conn.execute(_DELETE_OLDER_SQL, (int(cutoff_ts_utc),))
                        deleted = max(0, int(cur.rowcount or 0))
                    self._stats = self._read_stats(conn)
                    return deleted
        except sqlite3.Error as err:
            raise TelemetryStorageError(str(err)) from err


class HATelemetryStore:
    """Thin async Home Assistant executor wrapper around `TelemetryDatabase`."""

    def __init__(self, hass: HomeAssistant, db_path: Path | str) -> None:
        """Bind `TelemetryDatabase` to Home Assistant's executor pool."""
        self._hass = hass
        self.database = TelemetryDatabase(db_path)

    @property
    def db_path(self) -> Path:
        """Filesystem path of the SQLite database."""
        return self.database.db_path

    @property
    def stats(self) -> TelemetryStats:
        """Cached `TelemetryStats` (O(1), non-blocking)."""
        return self.database.stats

    @property
    def row_count(self) -> int:
        """Cached total row count (O(1), non-blocking)."""
        return self.database.row_count

    @property
    def oldest_ts_utc(self) -> int:
        """Cached oldest UTC epoch timestamp (O(1), non-blocking)."""
        return self.database.oldest_ts_utc

    @property
    def latest_ts_utc(self) -> int:
        """Cached latest UTC epoch timestamp (O(1), non-blocking)."""
        return self.database.latest_ts_utc

    async def async_initialize(
        self,
    ) -> tuple[TelemetryStats, dict[str, float | int] | None]:
        """Initialize SQLite schema and load initial stats + latest row off-loop."""
        result: tuple[
            TelemetryStats, dict[str, float | int] | None
        ] = await self._hass.async_add_executor_job(self.database.initialize)
        return result

    async def async_append_row(
        self, row: Mapping[str, float | int | None]
    ) -> TelemetryStats:
        """Persist one 5-minute row off the event loop."""
        result: TelemetryStats = await self._hass.async_add_executor_job(
            self.database.append_row, row
        )
        return result

    async def async_get_columns(
        self,
        max_rows: int = RINGBUFFER_ROWS,
        *,
        max_ts_utc: int | None = None,
        min_ts_utc: int | None = None,
    ) -> dict[str, list[float | int]]:
        """Read chronological columns off the event loop."""
        result: dict[str, list[float | int]] = await self._hass.async_add_executor_job(
            functools.partial(
                self.database.get_columns,
                max_rows,
                max_ts_utc=max_ts_utc,
                min_ts_utc=min_ts_utc,
            )
        )
        return result

    async def async_prune_old_rows(
        self, retention_days: int = TELEMETRY_RETENTION_DAYS
    ) -> int:
        """Prune rows older than `retention_days` off the event loop."""
        result: int = await self._hass.async_add_executor_job(
            self.database.prune_old_rows, retention_days
        )
        return result
