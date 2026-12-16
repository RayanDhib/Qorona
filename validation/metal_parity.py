"""Validation study: Apple GPU against CPU agreement of the Q⊥ volume build (report-only).

The Apple GPU tier computes in float32, because Metal has no double precision. Its volume agrees
with the float64 CPU tier to a tolerance, not bit for bit. This study prints that tolerance for a
set of small cases, at the tolerance of the volume build (``rtol`` 1e-4).

Line cases compare log₁₀ Q⊥ of single field lines: the first kernel pass of the tier (the deviation
transport along the line through each seed) against :func:`~qorona.squashing.compute_squashing` on
the CPU.

    (a) the analytic PFSS dipole, a colatitude sweep clear of the separatrices;
    (b) the dipole sampled on a grid, once for each radial law (logarithmic, power-law, uniform);
    (c) a tilted dipole on a grid, which depends on the azimuth;
    (d) a band of seeds around each separatrix of the analytic dipole;
    (e) the tilted dipole on a grid whose domain stops at colatitudes 30° and 150°.

Volume cases compare whole volumes: :func:`~qorona.squashing.volume.build_volume_paint` with
``device="gpu"`` against ``device="cpu"``.

    (f) the tilted dipole with the ``neutral`` closed-loop polarity convention, and a tilted dipole
        that is moved off centre with the ``dominant`` convention;
    (g) the tilted dipole in the colatitude band of (e);
    (h) the tilted dipole on a volume grid whose radial law differs from that of the field grid;
    (i) the analytic dipole;
    (j) the dipole sampled on a grid, on a volume grid with 96 and then with 100 azimuth nodes.

Each volume case prints the agreement for the whole volume, and then apart for the innermost radial
layer, the two outermost layers and the layers between them. The two tiers settle three kinds of
tie differently, because the tie falls to either side with rounding:

- A boundary seed lies on the inner or the outer sphere, which is also the edge of a radial layer.
  This is why the innermost and the outermost layers agree less well than the others.
- One foot of each line is its seed, at the centre of a boundary-map pixel. The cubic read of the
  map there reaches two pixels to one side, so an undefined pixel two pixels away removes the value
  of the line, or does not. Case (g) has many undefined pixels, at the edges of its band.
- Half of the seeds lie on a voxel face in azimuth when the boundary maps have twice the azimuth
  count of the volume grid, as in the quality presets. A line of an axisymmetric field stays at its
  azimuth, so it stays on that face along its whole length. Case (i) is this worst case, and so is
  (j) with 96 nodes. With 100 nodes few seeds lie on a face, and the same field agrees as in (f).

The ``dominant`` convention gives a closed line the sign of the foot with the stronger radial field.
The two feet of a line of a centred dipole are equally strong, which is one more tie, so case (f)
moves the dipole off centre for that convention.

The Apple GPU adds the lines of a voxel in an order that changes from run to run. The last digits
of a figure can therefore change between two runs. So can the polarity count of a symmetric field,
in a voxel where the two signs cancel.

This is **report-only**: it prints the distributions and asserts **nothing**. The correctness gate
of Q⊥ is ``tests/test_dipole_squashing.py``, which runs on the CPU.

Run on demand, on a Mac with Apple silicon:

    python validation/metal_parity.py
"""

from __future__ import annotations

import numpy as np

from qorona.accel.metal import have_metal
from qorona.accel.metal_kernels import VolumeBuild
from qorona.field import PfssDipoleField, SampledField
from qorona.field.base import Field
from qorona.geometry import spherical_to_cartesian
from qorona.resample.grid import (
    GHOST,
    LogarithmicSpacing,
    PowerLawSpacing,
    RadialSpacing,
    SphericalGrid,
    UniformSpacing,
    pad_field,
)
from qorona.squashing import compute_squashing
from qorona.squashing.volume import QPerpVolume, build_volume_paint
from qorona.trace import DEFAULT_TURN_GUARD

#: Seed radius of the line cases (just above the inner boundary).
R_SEED = 1.01
#: Radial extent of every gridded case.
R_INNER, R_OUTER = 1.0, 2.5
#: Step control of the volume build, used for both tiers in every case.
RTOL, CFL, MAX_STEPS, MAX_REVERSALS = 1e-4, 0.5, 10_000, 8
#: Colatitude band of the cases (e) and (g).
BAND = (np.deg2rad(30.0), np.deg2rad(150.0))


def _grid(
    spacing: RadialSpacing | None = None,
    *,
    n_phi: int = 96,
    colatitude_extent: tuple[float, float] | None = None,
) -> SphericalGrid:
    """Return the small mesh of the gridded cases, with the given radial law and domain."""
    spacing = spacing or LogarithmicSpacing(R_INNER, R_OUTER)
    return SphericalGrid(
        spacing, n_r=16, n_theta=48, n_phi=n_phi, colatitude_extent=colatitude_extent
    )


def _seeds(colatitude_deg: np.ndarray, azimuths: np.ndarray | None = None) -> np.ndarray:
    """Return Cartesian seeds at ``R_SEED`` over the outer product of colatitudes and azimuths."""
    colatitude = np.deg2rad(np.asarray(colatitude_deg, dtype=np.float64))
    azimuths = np.array([0.7]) if azimuths is None else azimuths
    spherical = np.stack(
        [
            np.full(colatitude.size * azimuths.size, R_SEED),
            np.tile(colatitude, azimuths.size),
            np.repeat(azimuths, colatitude.size),
        ],
        axis=-1,
    )
    return spherical_to_cartesian(spherical)


def _sampled_dipole(
    grid: SphericalGrid, tilt_deg: float = 0.0, centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> SampledField:
    """Sample the PFSS dipole onto ``grid``, tilted by ``tilt_deg`` about the y-axis, at ``centre``.

    A tilted dipole depends on the azimuth. Points are rotated into the dipole frame with ``P @ R``
    (row-wise ``Rᵀ·p``), the dipole B is evaluated there, and the vector is rotated back.
    """
    angle = np.deg2rad(tilt_deg)
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])
    nodes = grid.node_points().reshape(-1, 3) - np.asarray(centre)
    b_dipole_frame = PfssDipoleField().sample(nodes @ rotation, gradient=False).b
    b = (rotation @ b_dipole_frame[..., None])[..., 0]
    b = b.reshape((grid.n_r, grid.n_theta, grid.n_phi, 3))
    return SampledField(grid, pad_field(b), normalization="test")


def _log_q_cpu(field: Field, seeds: np.ndarray) -> np.ndarray:
    """Return log₁₀ Q⊥ of the line through each seed on the CPU tier (NaN where it has no value)."""
    q_perp = compute_squashing(
        field,
        seeds,
        rtol=RTOL,
        cfl=CFL,
        max_steps=MAX_STEPS,
        max_reversals=MAX_REVERSALS,
        device="cpu",
        show_progress=False,
    ).q_perp
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(q_perp) & (q_perp > 0.0), np.log10(q_perp), np.nan)


def _log_q_gpu(field: Field, seeds: np.ndarray) -> np.ndarray:
    """Return log₁₀ Q⊥ of the line through each seed from the first pass of the Apple GPU tier."""
    guard = DEFAULT_TURN_GUARD
    with VolumeBuild(
        field._jit_field(),  # type: ignore[attr-defined]
        rtol=RTOL,
        cfl=CFL,
        max_steps=MAX_STEPS,
        max_reversals=MAX_REVERSALS,
        turn_cos=guard.cos_threshold,
        turn_radius=guard.radius,
        weak_threshold=guard.weak_fraction * field.reference_strength(),
        turn_min=guard.min_turns,
    ) as build:
        build.squash(seeds)
        return build.maps().astype(np.float64)


def _report_lines(name: str, field: Field, seeds: np.ndarray) -> None:
    """Print the agreement of log₁₀ Q⊥ between the two tiers for the lines of one case."""
    cpu = _log_q_cpu(field, seeds)
    gpu = _log_q_gpu(field, seeds)
    in_cpu, in_gpu = np.isfinite(cpu), np.isfinite(gpu)
    both = in_cpu & in_gpu
    print(
        f"\n  [{name}]  lines {len(seeds)}  value on both {int(both.sum())}  "
        f"only on the CPU {int((in_cpu & ~in_gpu).sum())}  "
        f"only on the GPU {int((~in_cpu & in_gpu).sum())}"
    )
    if not both.any():
        return
    difference = np.abs(gpu[both] - cpu[both])
    print(
        f"      |Δ log₁₀ Q⊥|  median {np.median(difference):.1e}  "
        f"p99 {np.percentile(difference, 99):.1e}  max {difference.max():.1e}  "
        f">0.01 dex: {int((difference > 0.01).sum())}"
    )
    for worst in np.argsort(difference)[-3:][::-1]:
        print(
            f"      worst: log₁₀ Q⊥ GPU {gpu[both][worst]:.5f}  CPU {cpu[both][worst]:.5f}  "
            f"Δ {difference[worst]:.1e}"
        )


def _volume(field: Field, grid: SphericalGrid, device: str, closed: str) -> QPerpVolume:
    """Build the painted volume of ``field`` on ``grid`` with one tier."""
    return build_volume_paint(
        field,
        grid,
        supersample=2,
        closed=closed,
        rtol=RTOL,
        cfl=CFL,
        max_steps=MAX_STEPS,
        max_reversals=MAX_REVERSALS,
        device=device,
        show_progress=False,
    )


def _report_volume(name: str, field: Field, grid: SphericalGrid, closed: str = "neutral") -> None:
    """Print the agreement of the painted volume between the two tiers for one case."""
    cpu = _volume(field, grid, "cpu", closed)
    gpu = _volume(field, grid, "gpu", closed)
    interior = (slice(GHOST, -GHOST), slice(GHOST, -GHOST), slice(GHOST, -GHOST), 0)
    log_cpu, log_gpu = cpu.log_q_perp[interior], gpu.log_q_perp[interior]
    assert cpu.polarity is not None and gpu.polarity is not None
    pol_cpu, pol_gpu = cpu.polarity[interior], gpu.polarity[interior]
    print(f"\n  [{name}]  voxels {log_cpu.size}")
    layers = (
        ("whole volume", slice(None)),
        ("innermost layer", slice(0, 1)),
        ("two outermost layers", slice(-2, None)),
        ("layers between", slice(1, -2)),
    )
    for label, layer in layers:
        a, b = log_cpu[layer], log_gpu[layer]
        in_cpu, in_gpu = np.isfinite(a), np.isfinite(b)
        both = in_cpu & in_gpu
        difference = np.abs(b[both] - a[both])
        flips = int((pol_cpu[layer][both] != pol_gpu[layer][both]).sum())
        print(
            f"      {label:21s} value on both {both.mean():7.2%}  "
            f"only CPU {int((in_cpu & ~in_gpu).sum()):5d}  "
            f"only GPU {int((~in_cpu & in_gpu).sum()):5d}  "
            f">0.01 dex {(difference > 0.01).mean():8.4%}  "
            f">0.1 dex {(difference > 0.1).mean():8.4%}  "
            f"max {difference.max():.1e}  polarity differs {flips}"
        )


def main() -> None:
    """Run the line cases and the volume cases, and print the agreement of each."""
    if not have_metal():
        print("\n  This machine has no Apple GPU tier (it needs a Mac with Apple silicon).")
        return
    dipole = PfssDipoleField()
    separatrix = float(np.degrees(dipole.separatrix_colatitude(R_SEED)))
    print(f"\n  separatrix colatitude at the seed radius: {separatrix:.4f} deg")
    print("\n  Line cases: log₁₀ Q⊥ of single lines, Apple GPU (float32) against CPU (float64)")

    # (a) analytic dipole, colatitude sweep clear of the separatrices.
    sweep = np.linspace(5.0, 175.0, 171)
    clear = (np.abs(sweep - separatrix) > 1.0) & (np.abs(sweep - (180.0 - separatrix)) > 1.0)
    _report_lines("a: dipole (analytic)", dipole, _seeds(sweep[clear]))

    # (b) the dipole on a grid, for each radial law.
    laws: tuple[tuple[str, RadialSpacing], ...] = (
        ("logarithmic", LogarithmicSpacing(R_INNER, R_OUTER)),
        ("power-law", PowerLawSpacing(R_INNER, R_OUTER)),
        ("uniform", UniformSpacing(R_INNER, R_OUTER)),
    )
    for law_name, spacing in laws:
        _report_lines(
            f"b: gridded dipole, {law_name}", _sampled_dipole(_grid(spacing)), _seeds(sweep[clear])
        )

    # (c) tilted dipole on the grid, seeded across azimuths.
    azimuths = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    colatitudes = np.linspace(20.0, 160.0, 21)
    tilted = _sampled_dipole(_grid(), 30.0)
    _report_lines("c: tilted dipole", tilted, _seeds(colatitudes, azimuths))

    # (d) a band around each separatrix of the analytic dipole, without the seeds a hair from a
    # separatrix, whose lines run to the cusp null.
    north = np.linspace(separatrix - 2.0, separatrix + 2.0, 81)
    south = np.linspace(180.0 - separatrix - 2.0, 180.0 - separatrix + 2.0, 81)
    north = north[np.abs(north - separatrix) > 0.05]
    south = south[np.abs(south - (180.0 - separatrix)) > 0.05]
    _report_lines("d: near the separatrices", dipole, _seeds(np.concatenate([north, south])))

    # (e) the tilted dipole in a domain that stops at colatitudes 30 and 150 degrees. Some seeds
    # start beyond an edge, some lines cross one, and the added seeds lie close to an edge.
    banded = _sampled_dipole(_grid(colatitude_extent=BAND), 30.0)
    near_edges = np.array([29.9, 30.05, 30.2, 30.5, 149.5, 149.8, 149.95, 150.1])
    _report_lines(
        "e: tilted dipole, 30-150 deg",
        banded,
        _seeds(np.concatenate([colatitudes, near_edges]), azimuths),
    )

    print("\n  Volume cases: painted log₁₀ Q⊥ volume, Apple GPU (float32) against CPU (float64)")
    _report_volume("f: tilted dipole, closed neutral", tilted, tilted.grid)
    off_centre = _sampled_dipole(_grid(), 30.0, centre=(0.05, 0.03, 0.1))
    _report_volume("f: off-centre dipole, closed dominant", off_centre, off_centre.grid, "dominant")
    _report_volume("g: tilted dipole, 30-150 deg", banded, banded.grid)
    uniform = _grid(UniformSpacing(R_INNER, R_OUTER))
    _report_volume("h: tilted dipole, uniform volume grid", tilted, uniform)
    _report_volume("i: dipole (analytic)", dipole, _grid())
    gridded = _sampled_dipole(_grid())
    _report_volume("j: gridded dipole, 96 azimuth nodes", gridded, gridded.grid)
    _report_volume("j: gridded dipole, 100 azimuth nodes", gridded, _grid(n_phi=100))


if __name__ == "__main__":
    main()
