"""Parser for the VTK XML structured-grid container (``.vts``), appended-raw subset.

Model-agnostic container layer: returns the cell counts, the points, and the cell arrays keyed by
the file's own names, with the unit label of each array. A model reader in
:mod:`qorona.io.readers` attaches meaning. The supported subset is one piece, little-endian, with
arrays in ``format="appended"`` in one ``encoding="raw"`` payload, each with a byte-length
prefix. Base64 or compressed payloads are rejected with a clear error.

Format reference: VTK File Formats, XML ``StructuredGrid``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qorona.console import progress_bar

__all__ = ["ParsedVts", "parse_vts"]

_DTYPES: dict[str, np.dtype[Any]] = {
    "Float32": np.dtype("<f4"),
    "Float64": np.dtype("<f8"),
    "Int32": np.dtype("<i4"),
    "Int64": np.dtype("<i8"),
    "UInt32": np.dtype("<u4"),
    "UInt64": np.dtype("<u8"),
}

_APPENDED = re.compile(rb'<AppendedData\s+encoding="(\w+)"\s*>')
_ATTRIBUTE = re.compile(r'(\w+)="([^"]*)"')
_ELEMENT = re.compile(r"<(\w+)\b([^>]*?)(/?)>")
_ARRAY = re.compile(r"<DataArray\b([^>]*?)(?:/>|>(.*?)</DataArray>)", re.S)
_UNITS_LABEL = re.compile(
    r'<InformationKey\b[^>]*name="UNITS_LABEL"[^>]*>(.*?)</InformationKey>', re.S
)


@dataclass
class ParsedVts:
    """A parsed ``.vts``: the cell counts, the points, and the cell arrays with their units.

    The file stores index i fastest, so i is the last axis of each array here.

    Attributes
    ----------
    cells
        ``(n_i, n_j, n_k)`` number of cells along the three grid directions.
    points
        ``(n_k + 1, n_j + 1, n_i + 1, 3)`` float64 point coordinates.
    cell_data
        ``name -> (n_k, n_j, n_i)`` float64 cell arrays.
    units
        ``name -> unit label`` for each array that has a ``UNITS_LABEL`` key, the points included
        under their own name.
    points_name
        The name of the points array.
    """

    cells: tuple[int, int, int]
    points: np.ndarray
    cell_data: dict[str, np.ndarray]
    units: dict[str, str]
    points_name: str


def _attributes(text: str) -> dict[str, str]:
    return dict(_ATTRIBUTE.findall(text))


def _section(header: str, tag: str, path: Path) -> str:
    start = header.find(f"<{tag}")
    end = header.find(f"</{tag}>")
    if start < 0 or end < 0:
        raise ValueError(f"No <{tag}> section in {path.name}.")
    return header[start:end]


def parse_vts(
    path: str | Path, *, cell_arrays: tuple[str, ...] | None = None, show_progress: bool = True
) -> ParsedVts:
    """Parse an appended-raw ``.vts`` into its points and cell arrays.

    Parameters
    ----------
    path
        The ``.vts`` file.
    cell_arrays
        When given, read only these cell arrays.
    show_progress
        Whether to display reading progress.

    Returns
    -------
    ParsedVts
        The cell counts, the points, the cell arrays, and their unit labels.
    """
    path = Path(path)
    raw = path.read_bytes()
    appended = _APPENDED.search(raw)
    if appended is None:
        raise ValueError(
            f'No <AppendedData encoding="raw"> section in {path.name}; '
            f"only appended-raw VTS files are supported."
        )
    if appended.group(1) != b"raw":
        raise ValueError(
            f"Appended encoding {appended.group(1).decode()!r} in {path.name} is not "
            f'supported (only "raw"; base64 payloads are out of scope).'
        )
    header = raw[: appended.start()].decode("ascii", errors="replace")

    root = next((m for m in _ELEMENT.finditer(header) if m.group(1) == "VTKFile"), None)
    if root is None:
        raise ValueError(f"No <VTKFile> element in {path.name}.")
    file_attributes = _attributes(root.group(2))
    if file_attributes.get("type") != "StructuredGrid":
        raise ValueError(f"{path.name} is not a VTK StructuredGrid file.")
    if "compressor" in file_attributes:
        raise ValueError(f"Compressed VTS payloads are not supported ({path.name}).")
    if file_attributes.get("byte_order", "LittleEndian") != "LittleEndian":
        order = file_attributes["byte_order"]
        raise ValueError(f"Byte order {order!r} in {path.name} is not supported.")
    prefix = _DTYPES[file_attributes.get("header_type", "UInt32")]
    if header.count("<Piece") != 1:
        raise ValueError(f"{path.name} has more than one <Piece>; only one is supported.")

    grid = next((m for m in _ELEMENT.finditer(header) if m.group(1) == "StructuredGrid"), None)
    if grid is None or "WholeExtent" not in _attributes(grid.group(2)):
        raise ValueError(f"No StructuredGrid WholeExtent in {path.name}.")
    extent = [int(v) for v in _attributes(grid.group(2))["WholeExtent"].split()]
    cells = (extent[1] - extent[0], extent[3] - extent[2], extent[5] - extent[4])
    n_points = (cells[0] + 1) * (cells[1] + 1) * (cells[2] + 1)
    n_cells = cells[0] * cells[1] * cells[2]
    payload = raw.index(b"_", appended.end()) + 1

    def read_array(attributes: dict[str, str], count: int) -> np.ndarray:
        dtype = _DTYPES.get(attributes.get("type", ""))
        if dtype is None or attributes.get("format") != "appended" or "offset" not in attributes:
            raise ValueError(
                f"Unsupported DataArray {attributes.get('Name', '')!r} (type "
                f"{attributes.get('type')!r}, format {attributes.get('format')!r}) in {path.name}."
            )
        offset = payload + int(attributes["offset"])
        nbytes = int(np.frombuffer(raw, prefix, 1, offset)[0])
        if nbytes != count * dtype.itemsize:
            raise ValueError(
                f"DataArray {attributes.get('Name', '')!r} in {path.name} holds {nbytes} bytes; "
                f"{count * dtype.itemsize} expected."
            )
        values = np.frombuffer(raw, dtype, count, offset + prefix.itemsize)
        return values.astype(np.float64)

    point_arrays = list(_ARRAY.finditer(_section(header, "Points", path)))
    if len(point_arrays) != 1:
        raise ValueError(f"{path.name} must have one points array; found {len(point_arrays)}.")
    cell_matches = list(_ARRAY.finditer(_section(header, "CellData", path)))
    wanted = [
        match
        for match in cell_matches
        if cell_arrays is None or _attributes(match.group(1)).get("Name") in cell_arrays
    ]

    units: dict[str, str] = {}

    def unit_of(match: re.Match[str], name: str) -> None:
        label = _UNITS_LABEL.search(match.group(2) or "")
        if label is not None:
            units[name] = label.group(1).strip()

    with progress_bar(f"Reading {path.name}", 1 + len(wanted), enabled=show_progress) as tick:
        point_attributes = _attributes(point_arrays[0].group(1))
        if point_attributes.get("NumberOfComponents") != "3":
            raise ValueError(f"The points of {path.name} do not have 3 components.")
        points_name = point_attributes.get("Name", "points")
        points = read_array(point_attributes, 3 * n_points).reshape(
            cells[2] + 1, cells[1] + 1, cells[0] + 1, 3
        )
        unit_of(point_arrays[0], points_name)
        tick(1)
        cell_data: dict[str, np.ndarray] = {}
        for count, match in enumerate(wanted, start=2):
            attributes = _attributes(match.group(1))
            if attributes.get("NumberOfComponents", "1") != "1":
                continue
            name = attributes.get("Name", "")
            cell_data[name] = read_array(attributes, n_cells).reshape(cells[2], cells[1], cells[0])
            unit_of(match, name)
            tick(count)
    return ParsedVts(
        cells=cells, points=points, cell_data=cell_data, units=units, points_name=points_name
    )
