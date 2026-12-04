"""Reader for EUHFORIA heliospheric snapshots exported as VTK structured grids (``.vts``).

EUHFORIA is an inner-heliosphere MHD model. Each ``.vts`` file holds one snapshot and is named
after the snapshot time (``YYYY-MM-DDTHH-MM-SS.vts``). The cells form a regular (r, θ, φ) grid,
and the points are the cell corners in Cartesian au. Each array carries its unit as a
``UNITS_LABEL``. ``n`` is the total particle density, protons plus electrons, of a pure
hydrogen plasma, in cm⁻³: each particle carries half a proton mass, so the electron density is
``n / 2``. ``Br``, ``Bclt`` and ``Blon`` are the spherical field components in nT at the cell
centres. The longitudes are HEEQ longitudes, so the solution is in the Stonyhurst frame. The domain
does not reach the poles; the reader records its colatitude extent, which is a boundary of the
domain like the inner and outer shells.

EUHFORIA: Pomoell & Poedts (2018), J. Space Weather Space Clim. 8, A35.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy import constants
from astropy import units as u

from qorona.geometry.coordinates import spherical_to_cartesian, spherical_to_cartesian_vectors
from qorona.io.formats.vts import ParsedVts, parse_vts
from qorona.io.native import NativeSolution, SolutionMetadata, StructuredMesh
from qorona.io.readers.base import SolutionReader, synthesize_shell_boundaries
from qorona.io.readers.mas.hdf import spherical_mesh_points

#: The arrays the reader reads, with the unit label each must carry.
_UNITS = {"n": "cm^-3", "Br": "nT", "Bclt": "nT", "Blon": "nT"}
#: The unit label of the points.
_POINTS_UNIT = "au"
#: The physical mass density of one stored ``n`` unit: one particle of half a proton mass per cm³.
_DENSITY_UNIT = u.Unit(0.5 * constants.m_p.to(u.kg) / u.cm**3)
#: The snapshot time in the name of a snapshot file.
_NAME_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})")


def snapshot_timestamp(path: str | Path) -> str | None:
    """Return the UTC ISO-8601 snapshot time in the name of an EUHFORIA file, or ``None``.

    Each file is named after its snapshot time, ``YYYY-MM-DDTHH-MM-SS``. A renamed file without
    such a time gives ``None``.
    """
    match = _NAME_TIME.search(Path(path).name)
    if match is None:
        return None
    timestamp = f"{match.group(1)}T{match.group(2)}:{match.group(3)}:{match.group(4)}"
    try:
        datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    return timestamp


class EuhforiaVtsReader(SolutionReader):
    """Reader for EUHFORIA heliospheric ``.vts`` snapshots."""

    model = "euhforia"
    file_format = "vts"
    extensions = (".vts",)
    category = "heliosphere"
    frame = "stonyhurst"

    def __init__(self, variables: tuple[str, ...] | None = None) -> None:
        """Initialise the reader.

        Parameters
        ----------
        variables
            Not supported: an EUHFORIA ``.vts`` is self-describing (``n`` plus the spherical
            field components ``Br, Bclt, Blon``), so passing a value raises :class:`ValueError`.
        """
        if variables is not None:
            raise ValueError(
                "The EUHFORIA VTS reader reads a self-describing file; "
                "`variables` cannot be overridden."
            )

    @classmethod
    def recorded_timestamp(cls, path: str | Path) -> str | None:
        return snapshot_timestamp(path)

    def read(self, path: str | Path, *, show_progress: bool = True) -> NativeSolution:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Solution file not found: {path}")
        if path.suffix != ".vts":
            raise ValueError(f"Compressed .vts files are not supported ({path.name}).")
        parsed = parse_vts(path, cell_arrays=tuple(_UNITS), show_progress=show_progress)
        _check_units(parsed, path)

        r_edges, theta_edges, phi_edges = _edge_axes(parsed, path)
        au_in_r_sun = float((1.0 * u.au).to_value(u.R_sun))
        r_edges = r_edges * au_in_r_sun
        phi_centers = np.mod(0.5 * (phi_edges[1:] + phi_edges[:-1]), 2.0 * np.pi)
        phi_order = np.argsort(phi_centers)
        mesh = StructuredMesh(
            radii=0.5 * (r_edges[1:] + r_edges[:-1]),
            colatitudes=0.5 * (theta_edges[1:] + theta_edges[:-1]),
            azimuths=phi_centers[phi_order],
        )

        def cube(name: str) -> np.ndarray:
            """The ``(n_r, n_theta, n_phi)`` block of a cell array, azimuths in ``[0, 2π)``."""
            return parsed.cell_data[name].transpose(2, 1, 0)[:, :, phi_order].ravel()

        points = spherical_to_cartesian(spherical_mesh_points(mesh))
        b_spherical = np.column_stack([cube("Br"), cube("Bclt"), cube("Blon")])
        b_cartesian = spherical_to_cartesian_vectors(b_spherical, points)
        variables = {
            "rho": cube("n"),
            "Bx": b_cartesian[:, 0],
            "By": b_cartesian[:, 1],
            "Bz": b_cartesian[:, 2],
        }

        latitudes = 90.0 - np.degrees(theta_edges[[-1, 0]])
        metadata = SolutionMetadata(
            model=self.model,
            file_format=self.file_format,
            source_path=path,
            normalization="euhforia-physical",
            density_unit=_DENSITY_UNIT,
            mean_molecular_weight=1.0,
            dimension=3,
            n_equations=len(variables),
            element_type="point",
            category=self.category,
            extra={
                "native_mesh": "x".join(str(n) for n in mesh.shape),
                "radial_range": f"{r_edges[0]:.3f}-{r_edges[-1]:.3f}",
                "latitude_range": f"{latitudes[0]:.1f} to {latitudes[1]:.1f} deg",
                "native_time": repr(snapshot_timestamp(path)),
            },
        )
        nodes = points * u.R_sun
        return NativeSolution(
            nodes=nodes,
            connectivity=np.empty((0, 8), dtype=np.int32),
            cell_centers=nodes,
            variables=variables,
            boundaries=synthesize_shell_boundaries(float(r_edges[0]), float(r_edges[-1])),
            metadata=metadata,
            structured=mesh,
            colatitude_extent=(float(theta_edges[0]), float(theta_edges[-1])),
        )


def _check_units(parsed: ParsedVts, path: Path) -> None:
    """Stop with an error when an array is missing or its unit label is not the expected one."""
    missing = sorted(set(_UNITS) - set(parsed.cell_data))
    if missing:
        raise ValueError(f"{path.name} lacks required cell arrays {missing}.")
    expected = {parsed.points_name: _POINTS_UNIT, **_UNITS}
    wrong = {
        name: parsed.units.get(name)
        for name, unit in expected.items()
        if parsed.units.get(name) != unit
    }
    if wrong:
        found = ", ".join(f"{name} {label!r}" for name, label in wrong.items())
        raise ValueError(f"{path.name}: unexpected unit labels ({found}); expected {expected}.")


def _edge_axes(parsed: ParsedVts, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the radial, colatitude and longitude edge axes of the grid points.

    The longitude axis increases and spans 2π. Stops with an error when the points do not form a
    product of the three axes, or when the longitudes do not close the circle.
    """
    points = parsed.points
    radius = np.linalg.norm(points, axis=-1)
    r_edges = radius[0, 0, :]
    theta_edges = np.arccos(np.clip(points[0, :, 0, 2] / radius[0, :, 0], -1.0, 1.0))
    middle = points.shape[1] // 2
    phi_edges = np.unwrap(np.arctan2(points[:, middle, 0, 1], points[:, middle, 0, 0]))

    r, theta, phi = np.meshgrid(r_edges, theta_edges, phi_edges, indexing="ij")
    product = spherical_to_cartesian(np.stack([r, theta, phi], axis=-1)).transpose(2, 1, 0, 3)
    tolerance = 1.0e-9 * float(r_edges.max())
    if np.abs(product - points).max() > tolerance:
        raise ValueError(f"The points of {path.name} do not form a regular (r, θ, φ) grid.")
    if np.any(np.diff(r_edges) <= 0) or np.any(np.diff(theta_edges) <= 0):
        raise ValueError(f"The radial or colatitude axis of {path.name} does not increase.")
    span = phi_edges[-1] - phi_edges[0]
    if np.any(np.diff(phi_edges) <= 0) or abs(span - 2.0 * np.pi) > 1.0e-6:
        raise ValueError(
            f"The longitudes of {path.name} span {np.degrees(span):.3f} deg; "
            f"the reader needs a full 360 deg."
        )
    return r_edges, theta_edges, phi_edges
