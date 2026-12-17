"""SQLite storage of readings and calibration. Audio is never stored.

Levels are stored in dBFS, and the calibration offset is applied when reading, so a
later calibration also corrects earlier readings of the same device.
"""

import sqlite3
import threading
from contextlib import closing
from pathlib import Path

from noise_ai import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    time REAL NOT NULL,
    device_id TEXT NOT NULL,
    dbfs_a REAL NOT NULL,
    label TEXT,
    confidence REAL
);
CREATE INDEX IF NOT EXISTS readings_by_device ON readings (device_id, time);
CREATE TABLE IF NOT EXISTS calibrations (
    device_id TEXT NOT NULL,
    offset_db REAL NOT NULL
);
"""


class Storage:
    def __init__(self, path: str | Path = config.DATABASE_FILE) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.executescript(_SCHEMA)

    def close(self) -> None:
        self._connection.close()

    def _query(self, sql: str, parameters: tuple) -> list[sqlite3.Row]:
        with self._lock, closing(self._connection.execute(sql, parameters)) as cursor:
            return cursor.fetchall()

    def _write(self, sql: str, parameters: tuple) -> None:
        with self._lock, self._connection:
            self._connection.execute(sql, parameters)

    def add_reading(
        self,
        time: float,
        device_id: str,
        dbfs_a: float,
        label: str | None,
        confidence: float | None,
    ) -> None:
        self._write(
            "INSERT INTO readings VALUES (?, ?, ?, ?, ?)",
            (time, device_id, dbfs_a, label, confidence),
        )

    def readings(self, device_id: str, since: float) -> list[sqlite3.Row]:
        """Readings since a Unix time, oldest first."""
        return self._query(
            "SELECT time, dbfs_a, label, confidence FROM readings "
            "WHERE device_id = ? AND time >= ? ORDER BY time",
            (device_id, since),
        )

    def add_calibration(self, device_id: str, offset_db: float) -> None:
        self._write(
            "INSERT INTO calibrations VALUES (?, ?)", (device_id, offset_db)
        )

    def clear_calibration(self, device_id: str) -> None:
        self._write("DELETE FROM calibrations WHERE device_id = ?", (device_id,))

    def calibration(self, device_id: str) -> tuple[float | None, int]:
        """(mean offset in dB, number of reference readings); offset may be None."""
        row = self._query(
            "SELECT AVG(offset_db) AS offset_db, COUNT(*) AS n "
            "FROM calibrations WHERE device_id = ?",
            (device_id,),
        )[0]
        return row["offset_db"], row["n"]
