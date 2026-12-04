"""Model-agnostic container for an MHD solution.

Every reader, regardless of source model or file format, produces a
``NativeSolution``: the raw mesh and cell-centred fields on their native grid,
in the model's own units. All format- and model-specific knowledge lives in the
readers; everything downstream (resampling onto Qorona's internal mesh, tracing,
squashing-factor computation, rendering) consumes only this structure.

Field values are kept in their native normalization (recorded in the metadata);
converting them to physical units is a separate, explicit step. Coordinates are
unambiguous and are carried as astropy quantities in solar radii.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.units import Quantity
from scipy.interpolate import RegularGridInterpolator


@dataclass
class Boundary:
    """A tagged boundary surface of the mesh (e.g. the inner/outer sphere).

    Attributes
    ----------
    name
        Canonical role of the surface: ``"inner"`` or ``"outer"`` (``"boundary_<i>"`` when the
        tagged surfaces are not the expected two).
    source_name
        The boundary's name in the source file (e.g. ``"Inlet"``, ``"Outlet"``).
    faces
        ``(n_faces, n_nodes_per_face)`` node indices into ``NativeSolution.nodes``.
    adjacent_cells
        ``(n_faces,)`` index of the cell adjacent to each face.
    mean_radius
        Mean radial distance of the surface's nodes.
    """

    name: str
    source_name: str
    faces: np.ndarray
    adjacent_cells: np.ndarray
    mean_radius: Quantity

    @property
    def n_faces(self) -> int:
        """Number of boundary faces."""
        return int(self.faces.shape[0])


@dataclass
class StructuredMesh:
    """Structured spherical axes of a solution whose points form a regular (r, θ, φ) grid.

    Carried by readers of structured models (e.g. MAS) alongside the generic point cloud, so
    the resample stage can interpolate directly on the native axes instead of fitting the
    scattered points.

    Attributes
    ----------
    radii
        ``(n_r,)`` node radii in R_sun, strictly increasing.
    colatitudes
        ``(n_theta,)`` node colatitudes in radians; may overhang ``[0, π]``.
    azimuths
        ``(n_phi,)`` node azimuths in radians, periodic over ``2π``.
    """

    radii: np.ndarray
    colatitudes: np.ndarray
    azimuths: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        """Grid shape ``(n_r, n_theta, n_phi)``."""
        return (len(self.radii), len(self.colatitudes), len(self.azimuths))

    def interpolator(self, values: np.ndarray) -> RegularGridInterpolator:
        """A linear interpolator over these axes for one ``(n_r, n_theta, n_phi)`` block.

        The azimuth axis is padded with a wrapped column on each side that does not already
        cover the periodic seam, so queries anywhere in ``[0, 2π)`` interpolate; r and θ
        queries outside the axes extrapolate linearly (callers clamp where edge extension is
        wanted).
        """
        azimuths = self.azimuths
        padded = values
        lead = self.azimuths[-1] - 2.0 * np.pi
        if lead < azimuths[0]:
            azimuths = np.concatenate(([lead], azimuths))
            padded = np.concatenate((values[:, :, -1:], padded), axis=2)
        trail = self.azimuths[0] + 2.0 * np.pi
        if trail > azimuths[-1]:
            azimuths = np.concatenate((azimuths, [trail]))
            padded = np.concatenate((padded, values[:, :, :1]), axis=2)
        return RegularGridInterpolator(
            (self.radii, self.colatitudes, azimuths),
            padded,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )


@dataclass
class SolutionMetadata:
    """Provenance and descriptive metadata for a solution.

    ``length_unit`` is the physical length of one coordinate unit. The geometry reads coordinates
    as solar radii either way. The unit matters only where a path length becomes metres, as in the
    absolute white-light brightness. ``density_unit`` is the physical mass density of one stored
    ``rho`` unit, or ``None`` when the reader does not know the conversion. A declared unit lets
    the white-light render report absolute brightness. ``mean_molecular_weight`` is the ``μ`` of the
    model's equation of state, ``p = 2 rho k T / (μ m_H)``, so the electron density is
    ``rho / (μ m_p)``. A reader that declares ``density_unit`` also declares
    ``mean_molecular_weight``; ``None`` falls back to
    :data:`qorona.field.density.MEAN_MOLECULAR_WEIGHT` (1.27). ``pressure_unit`` is the physical
    pressure of one stored ``p`` unit and ``temperature_unit`` the temperature of one stored ``t``
    unit, or ``None`` when the reader does not know them; the EUV render needs one of the two to
    find the temperature. ``tr_temperature`` is the temperature (K) below which the run broadens
    its transition region, when the files record it, else ``None``. ``category`` must equal the
    reader's :attr:`~qorona.io.readers.base.SolutionReader.category`.
    """

    model: str
    file_format: str
    source_path: Path
    normalization: str
    dimension: int
    n_equations: int
    element_type: str
    category: str = "corona"
    length_unit: u.UnitBase = u.R_sun
    density_unit: u.UnitBase | None = None
    mean_molecular_weight: float | None = None
    pressure_unit: u.UnitBase | None = None
    temperature_unit: u.UnitBase | None = None
    tr_temperature: float | None = None
    extra: dict[str, str] = field(default_factory=dict)


@dataclass
class NativeSolution:
    """An MHD solution on its native mesh, in its native units.

    Attributes
    ----------
    nodes
        ``(n_nodes, 3)`` Cartesian node coordinates.
    connectivity
        ``(n_cells, n_nodes_per_cell)`` node indices defining each cell.
    cell_centers
        ``(n_cells, 3)`` Cartesian cell-centre coordinates.
    variables
        Cell-centred field values, keyed by name (native normalization).
    boundaries
        Tagged boundary surfaces, keyed by canonical role (typically ``"inner"``/``"outer"``).
    metadata
        Provenance and grid description.
    structured
        Native structured-spherical axes when the points form a regular grid (readers of
        structured models set it); ``None`` for unstructured meshes.
    colatitude_extent
        ``(theta_min, theta_max)`` colatitude edges of the model domain in radians, or ``None``
        when the domain reaches the poles. A reader sets it only when the cells of the model stop
        short of the poles (e.g. EUHFORIA, latitudes ±60°). The edges are a boundary of the domain,
        like the inner and outer shells: no result reads the field beyond them.
    """

    nodes: Quantity
    connectivity: np.ndarray
    cell_centers: Quantity
    variables: dict[str, np.ndarray]
    boundaries: dict[str, Boundary]
    metadata: SolutionMetadata
    structured: StructuredMesh | None = None
    colatitude_extent: tuple[float, float] | None = None

    @property
    def n_nodes(self) -> int:
        """Number of mesh nodes."""
        return int(self.nodes.shape[0])

    @property
    def n_cells(self) -> int:
        """Number of mesh cells."""
        return int(self.cell_centers.shape[0])

    @property
    def variable_names(self) -> list[str]:
        """Names of the available cell-centred fields."""
        return list(self.variables)

    def vector(self, *components: str) -> np.ndarray:
        """Assemble a vector field from its named scalar components.

        Parameters
        ----------
        *components
            Variable names of the components, in order (e.g. ``"Bx", "By", "Bz"``).

        Returns
        -------
        numpy.ndarray
            ``(n_cells, len(components))`` array of the stacked components.
        """
        return np.column_stack([self.variables[name] for name in components])

    @property
    def magnetic_field(self) -> np.ndarray:
        """``(n_cells, 3)`` cell-centred magnetic field (native normalization)."""
        return self.vector("Bx", "By", "Bz")

    def __repr__(self) -> str:
        return (
            f"<NativeSolution model={self.metadata.model!r} "
            f"cells={self.n_cells} nodes={self.n_nodes} "
            f"variables={self.variable_names} "
            f"boundaries={list(self.boundaries)}>"
        )


def radial_distance(points: Quantity) -> Quantity:
    """Return the radial distance ``|r|`` of Cartesian ``(..., 3)`` points."""
    return np.linalg.norm(points.to_value(u.R_sun), axis=-1) * u.R_sun
