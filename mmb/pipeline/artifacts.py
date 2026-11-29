"""Shared on-disk artifact helpers for both pipelines."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


EVOLUTIONARY_SCHEMA_VERSION = 5
PDQ_SCHEMA_VERSION = 5


class ParquetBuffer:
    """Incremental crash-safe Parquet writer."""

    def __init__(
        self,
        path: Path,
        compression: str = "zstd",
        flush_interval: int = 100,
        file_metadata: dict[bytes, bytes] | None = None,
    ) -> None:
        self._path = path
        self._compression = compression
        self._flush_interval = flush_interval
        self._buf: list[dict[str, Any]] = []
        self._writer: pq.ParquetWriter | None = None
        self._total_rows: int = 0
        self._file_metadata: dict[bytes, bytes] | None = file_metadata

    def append(self, row: dict[str, Any]) -> None:
        """Append one row. Triggers a flush when the buffer is full."""
        self._buf.append(row)
        if len(self._buf) >= self._flush_interval:
            self._flush()

    def append_many(self, rows: list[dict[str, Any]]) -> None:
        """Append multiple rows, flushing when the buffer fills."""
        for row in rows:
            self.append(row)

    def _flush(self) -> None:
        """Write buffered rows as one row group."""
        if not self._buf:
            return
        table = pa.Table.from_pylist(self._buf)
        if self._file_metadata:
            existing = dict(table.schema.metadata or {})
            existing.update(self._file_metadata)
            table = table.replace_schema_metadata(existing)
        if self._writer is None:
            self._writer = pq.ParquetWriter(
                str(self._path),
                table.schema,
                compression=self._compression,
            )
        self._writer.write_table(table)
        self._total_rows += len(self._buf)
        self._buf = []
        logger.debug("Flushed %d rows to %s", self._total_rows, self._path.name)

    def close(self) -> None:
        """Flush remaining rows and close the writer (idempotent)."""
        self._flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    @property
    def total_rows(self) -> int:
        """Rows flushed to disk so far (excludes in-memory buffer)."""
        return self._total_rows

    @property
    def buffered_rows(self) -> int:
        """Rows in memory awaiting next flush."""
        return len(self._buf)

    def __enter__(self) -> ParquetBuffer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
