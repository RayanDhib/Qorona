"""EUHFORIA solution readers (one reader per file format)."""

from qorona.io.readers.euhforia.vts import EuhforiaVtsReader, snapshot_timestamp

__all__ = ["EuhforiaVtsReader", "snapshot_timestamp"]
