"""The typed run-configuration schema: every parameter, its default, and its validation.

A small package of **frozen dataclasses** that is the single source of truth for Qorona's run
parameters. They mirror the pipeline call signatures one-to-one (so :mod:`qorona.pipeline` is a thin
adapter and no default or name drifts to a second place), validate eagerly in ``__post_init__`` with
a friendly message, and each exposes :meth:`to_provenance`, the JSON-safe mapping consumed by the
on-image stamp, the volume artifact, and the end-of-run summary.

The CLI populates these from ``--flags``; a YAML/TOML loader or light GUI would be just another
front-end that constructs the same dataclasses, leaving the pipeline and schema untouched.

Defaults mirror the engine functions' own (the volume builders and ``render`` define
``clamp`` / ``occult`` / ``supersample`` / ``paint_step`` / ``rtol``), so the schema only
*names* each number, it never re-invents one. The shell-dependent geometry fields (the grid radii,
the camera FOV, the LOS step, the occulter radii, the Q-map shell) instead default to ``None``
sentinels resolved by solution category in :mod:`qorona.pipeline.run`: the locked coronal constants
for a coronal solution, or a value derived from the resolved shell for a heliospheric one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from qorona import __version__

#: Allowed values for the string-keyed selectors, surfaced in the friendly validation messages and
#: dispatched on by :mod:`qorona.pipeline`.
SPACING_LAWS = ("logarithmic", "power", "uniform")
RESAMPLERS = ("auto", "knn-mls", "nearest-cell", "structured")
VOLUME_BUILDERS = ("paint", "per-voxel", "reference")
CLOSED_TREATMENTS = ("neutral", "dominant")
POLARITY_MODES = ("none", "hue")
WEIGHTING_PRESETS = ("large-fov", "small-fov")
THOMSON_MODES = ("K", "pB")
DISPLAY_MODES = ("balanced", "raw", "coverage")
OCCULT_MODES = ("eclipse", "opaque", "composite", "none")
BRIGHTNESS_OCCULT_MODES = ("eclipse", "none")
ANNOTATE_POSITIONS = ("bottom-left", "bottom-right", "top-left", "top-right")
ANNOTATE_CONTENTS = ("full", "date")
FIELDLINE_SHOW = ("all", "open", "closed")
FIELDLINE_SEEDING = ("limb", "uniform")
FIELDLINE_COLOUR = ("rainbow", "polarity")
BRIGHTNESS_COMPONENTS = ("polarized", "total")
BRIGHTNESS_VIGNETTES = ("adaptive", "newkirk", "none", "wow")
BRIGHTNESS_SCALINGS = ("linear", "log")
#: The brightness units. ``auto`` gives absolute units (mean solar brightness) when the density
#: unit is known, and relative units otherwise. ``relative`` always gives relative units.
BRIGHTNESS_SCALES = ("auto", "relative")
#: Heliographic frames a solution's longitudes may be in; both share the solar rotation axis.
SOLUTION_FRAMES = ("carrington", "stonyhurst")
#: Accepted spellings beyond the canonical names (HEEQ is Stonyhurst in Cartesian form).
FRAME_ALIASES = {"heeq": "stonyhurst"}
#: The frame every consumer assumes when none was declared.
DEFAULT_FRAME = "carrington"
#: The frame of an Icarus snapshot. The CLI sets it for Icarus input, and the user cannot. It turns
#: with the Sun at a sidereal period of 24.47 days, and an :class:`IcarusRunConfig` anchors it.
ICARUS_FRAME = "icarus"
EXPORT_FORMATS = ("npz", "fits", "sunjson")
RENDER_EXPORT_FORMATS = ("fits",)
QMAP_EXPORT_FORMATS = ("npz",)
FIELDLINES_EXPORT_FORMATS = ("sunjson",)
#: The movie formats of ``qorona rotate``, by file suffix.
MOVIE_FORMATS = ("mp4", "gif")

#: File suffix per export format where it differs from the format name (SunJSON is a .json file).
_EXPORT_SUFFIXES = {"sunjson": "json"}
DEVICE_MODES = ("auto", "gpu", "cpu")
PRECISION_MODES = ("float64", "mixed", "float32")

#: The theoretical Q⊥ floor in log₁₀; the render's default display lower clamp (mirrors
#: ``qorona.render.los.LOG_FLOOR``).
_LOG_FLOOR = math.log10(2.0)

#: Locked coronal values for the category-resolved defaults: the internal shell, the
#: camera field of view (full width, R_sun), the LOS step, the occulter radii, and the
#: Q-map shell radius. A ``None`` in the corresponding config field resolves to these for
#: coronal solutions; heliospheric solutions derive the value from the resolved shell
#: instead (the laws live with the resolvers in :mod:`qorona.pipeline.run`).
CORONAL_SHELL = (1.0, 12.5)
CORONAL_FOV = 12.5
CORONAL_STEP = 0.02
CORONAL_R_OCCULT = 1.0
CORONAL_WL_R_OCCULT = 1.02
CORONAL_QMAP_RADIUS = 3.0
#: Category-keyed default sub-observer latitude (deg), fixed per category rather than shell-derived.
#: The coronal view is edge-on (0). The heliospheric orthographic overview looks at the equatorial
#: plane from solar north (90). The heliospheric perspective view lies in the solar equatorial
#: plane (0).
CORONAL_LATITUDE = 0.0
HELIO_LATITUDE = 90.0
HELIO_PERSPECTIVE_LATITUDE = 0.0
#: The camera projections. The orthographic camera has parallel lines of sight from an observer at
#: infinity (the coronal default). The perspective camera has lines of sight that fan out from an
#: observer at a finite distance (the heliospheric default).
CAMERA_PROJECTIONS = ("orthographic", "perspective")
#: The zenithal projections of the perspective camera, by FITS projection code (mirrors
#: ``qorona.geometry.camera.PROJECTION_CODES``).
PROJECTION_CODES = ("arc", "tan")
#: Heliospheric derivation laws: fov = HELIO_FOV_FACTOR x outer_radius;
#: step = fov / STEP_PER_FOV; wl occulter = WL_OCCULT_FACTOR x inner_radius;
#: Q-map shell = HELIO_QMAP_FACTOR x inner_radius.
HELIO_FOV_FACTOR = 2.0
STEP_PER_FOV = 1250.0
WL_OCCULT_FACTOR = 1.02
HELIO_QMAP_FACTOR = 3.0
#: The EUV plasma grid: from the coronal inner radius to EUV_OUTER_RADIUS (R_sun), logarithmic,
#: with EUV_N_R radial nodes (a 2 Mm base cell) and the field grid's angular nodes. Collisional
#: EUV emission beyond 3 R_sun is negligible next to the disk.
EUV_OUTER_RADIUS = 3.0
EUV_N_R = 384
#: The EUV line-of-sight step (R_sun): 0.7 Mm, a third of the plasma grid's base cell.
EUV_STEP = 0.001
#: The image size (pixels) of the EUV render when no instrument frame sets it.
EUV_DEFAULT_DIMENSION = 1024


def _require(condition: bool, message: str) -> None:
    """Raise :class:`ValueError` with ``message`` unless ``condition`` holds (fail fast)."""
    if not condition:
        raise ValueError(message)


def _one_of(value: str, allowed: tuple[str, ...], name: str) -> None:
    """Validate that ``value`` is one of ``allowed``, naming the offending field on failure."""
    _require(value in allowed, f"{name} must be one of {allowed}, got {value!r}")


def _validate_turn_guard(
    max_turn_angle: float, radius: float, weak_fraction: float, min_turns: int
) -> None:
    """Validate the sharp-turn-guard thresholds shared by the volume and field-line configs."""
    _require(
        0.0 <= max_turn_angle < 180.0,
        f"max_turn_angle must be in [0, 180) degrees (0 disables the sharp-turn guard), "
        f"got {max_turn_angle}",
    )
    _require(radius > 0.0, f"turn_guard_radius must be > 0, got {radius}")
    _require(
        weak_fraction >= 0.0,
        f"turn_guard_weak_fraction must be >= 0 (0 disables the guard), got {weak_fraction}",
    )
    _require(min_turns >= 1, f"min_turns must be >= 1, got {min_turns}")


@dataclass(frozen=True)
class IcarusRunConfig:
    """The Icarus run settings that set the epoch and the frame of a snapshot.

    Icarus counts ``TIME`` in hours from the start of the simulation. The magnetogram time sits at
    ``TIME = 24 (relaxation + cme_insertion)``. At that time, Earth is at ``phi = delta_phi`` in
    the Icarus frame. The four values come from the ``&icarus_list`` group of the run's ``.par``
    file.

    Attributes
    ----------
    magnetogram_time
        UTC ISO-8601 time of the magnetogram.
    relaxation
        Relaxation period before the magnetogram time, in days.
    cme_insertion
        Extra delay before the magnetogram time, in days.
    delta_phi
        Earth's longitude in the Icarus frame at the magnetogram time, in degrees.
    """

    magnetogram_time: str
    relaxation: float
    cme_insertion: float = 0.0
    delta_phi: float = 0.0

    def __post_init__(self) -> None:
        _require(self.relaxation >= 0.0, f"relaxation must be >= 0 days, got {self.relaxation}")
        _require(
            self.cme_insertion >= 0.0, f"cme_insertion must be >= 0 days, got {self.cme_insertion}"
        )

    @property
    def magnetogram_hours(self) -> float:
        """The ``TIME`` value, in hours, of the magnetogram time."""
        return 24.0 * (self.relaxation + self.cme_insertion)

    def to_provenance(self) -> dict[str, object]:
        return {
            "magnetogram_time": self.magnetogram_time,
            "relaxation": self.relaxation,
            "cme_insertion": self.cme_insertion,
            "delta_phi": self.delta_phi,
        }

    @classmethod
    def from_provenance(cls, block: dict[str, object]) -> IcarusRunConfig:
        """Rebuild the settings from their :meth:`to_provenance` mapping."""
        return cls(
            magnetogram_time=str(block["magnetogram_time"]),
            relaxation=float(block["relaxation"]),  # type: ignore[arg-type]
            cme_insertion=float(block.get("cme_insertion", 0.0)),  # type: ignore[arg-type]
            delta_phi=float(block.get("delta_phi", 0.0)),  # type: ignore[arg-type]
        )


#: A solution frame as the frame-sensitive consumers take it. It is a frame name, the settings of
#: an Icarus run (that frame needs them), or ``None`` when no frame was declared.
SolutionFrame = str | IcarusRunConfig | None


def frame_from_provenance(input_block: dict[str, object]) -> SolutionFrame:
    """Return the solution frame recorded in a provenance ``input`` block."""
    frame = input_block.get("frame")
    run = input_block.get("icarus_run")
    if frame == ICARUS_FRAME and isinstance(run, dict):
        return IcarusRunConfig.from_provenance(run)
    return frame if isinstance(frame, str) else None


@dataclass(frozen=True)
class InputConfig:
    """The solution to read, the optional UTC timestamp from which CR/JD are derived, and the
    optional declaration of the heliographic frame its longitudes are in.

    The ``.CFmesh`` mesh carries no date, so a Carrington rotation and Julian date are *derived*
    from a user-supplied ``timestamp`` (UTC ISO-8601), never inferred; without it the CR/date
    provenance is simply absent. Likewise no file can tell whether its longitudes are Carrington
    or Stonyhurst: ``frame`` records the user's declaration (``"carrington"`` or
    ``"stonyhurst"``, with ``"heeq"`` accepted for the latter) and stays ``None`` when nothing
    was declared, which every frame-sensitive consumer takes as Carrington while saying so.

    An Icarus snapshot is in its own frame. With ``icarus_run`` set, ``frame`` is
    :data:`ICARUS_FRAME`, and the CLI derives ``timestamp`` from the run settings and ``TIME``.

    ``mean_molecular_weight`` overrides the ``μ`` that the reader declares for the model's equation
    of state. ``None`` keeps the reader's value.
    """

    path: Path
    model: str | None = None
    timestamp: str | None = None
    frame: str | None = None
    variables: tuple[str, ...] | None = None
    icarus_run: IcarusRunConfig | None = None
    mean_molecular_weight: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if self.mean_molecular_weight is not None:
            _require(
                self.mean_molecular_weight > 0.0,
                f"mean_molecular_weight must be > 0, got {self.mean_molecular_weight}",
            )
        if self.icarus_run is not None:
            _require(
                self.frame in (None, ICARUS_FRAME),
                f"an Icarus run is in the {ICARUS_FRAME} frame, got frame {self.frame!r}",
            )
            object.__setattr__(self, "frame", ICARUS_FRAME)
        elif self.frame is not None:
            # ICARUS_FRAME without run settings marks an Icarus input whose frame is unresolved.
            frame = FRAME_ALIASES.get(self.frame.lower(), self.frame.lower())
            _one_of(frame, (*SOLUTION_FRAMES, ICARUS_FRAME), "frame")
            object.__setattr__(self, "frame", frame)
        if self.variables is not None:
            object.__setattr__(self, "variables", tuple(self.variables))

    @property
    def solution_frame(self) -> SolutionFrame:
        """The frame as the frame-sensitive consumers take it (see :data:`SolutionFrame`)."""
        return self.icarus_run if self.icarus_run is not None else self.frame

    def to_provenance(self) -> dict[str, object]:
        block: dict[str, object] = {
            "path": str(self.path),
            "model": self.model,
            "timestamp": self.timestamp,
            "frame": self.frame,
            "variables": list(self.variables) if self.variables is not None else None,
        }
        if self.icarus_run is not None:
            block["icarus_run"] = self.icarus_run.to_provenance()
        if self.mean_molecular_weight is not None:
            block["mean_molecular_weight"] = self.mean_molecular_weight
        return block


@dataclass(frozen=True)
class GridConfig:
    """The internal regular spherical (r, θ, φ) grid the resampler and interpolant operate on.

    Node counts in each direction, the inner/outer shell radii, the radial spacing law, and the
    cell→grid resampler with its k-NN neighbour count (``n_neighbors``).
    ``auto`` resolves per solution: ``structured`` when the input carries structured axes,
    ``knn-mls`` otherwise.
    :class:`VolumeConfig`'s ``resolution_factor`` scales these node counts to
    the finer volume grid; the spacing law and radii are shared, so the field grid and the volume
    grid sit on the same shell at different pitch. ``None`` on either radius resolves by solution
    category (corona: the locked constant; heliosphere: derived from the resolved shell).
    """

    n_r: int = 192
    n_theta: int = 180
    n_phi: int = 360
    inner_radius: float | None = None
    outer_radius: float | None = None
    spacing: str = "logarithmic"
    resampler: str = "auto"
    n_neighbors: int = 48

    def __post_init__(self) -> None:
        _require(self.n_r >= 4, f"n_r must be >= 4, got {self.n_r}")
        _require(self.n_theta >= 4, f"n_theta must be >= 4, got {self.n_theta}")
        _require(
            self.n_phi >= 4 and self.n_phi % 2 == 0,
            f"n_phi must be even and >= 4 (pole reflection), got {self.n_phi}",
        )
        for name, radius in (
            ("inner_radius", self.inner_radius),
            ("outer_radius", self.outer_radius),
        ):
            _require(radius is None or radius > 0.0, f"{name} must be > 0, got {radius}")
        _require(
            self.inner_radius is None
            or self.outer_radius is None
            or self.inner_radius < self.outer_radius,
            f"need inner_radius < outer_radius, got "
            f"({self.inner_radius}, {self.outer_radius}) R_sun",
        )
        _one_of(self.spacing, SPACING_LAWS, "spacing")
        _one_of(self.resampler, RESAMPLERS, "resampler")
        _require(
            self.n_neighbors > 4,
            f"n_neighbors must exceed the four linear unknowns, got {self.n_neighbors}",
        )

    def to_provenance(self) -> dict[str, object]:
        return {
            "n_r": self.n_r,
            "n_theta": self.n_theta,
            "n_phi": self.n_phi,
            "inner_radius": self.inner_radius,
            "outer_radius": self.outer_radius,
            "spacing": self.spacing,
            "resampler": self.resampler,
            "n_neighbors": self.n_neighbors,
        }


@dataclass(frozen=True)
class VolumeConfig:
    """How the Q⊥ volume is baked: builder, the field→volume grid refinement, and the engine knobs.

    The default builder is ``paint``, the cheap high-resolution path that decouples interior
    resolution from cost, so it is the right default for experimentation; ``per-voxel`` (every
    voxel traced to its feet and filled from the boundary maps: complete coverage, cost
    proportional to the voxel count) and ``reference`` (the full-transport-per-voxel validation
    ground truth) are selectable. ``supersample`` and ``paint_step`` are read only by the builders
    that use them (``reference`` uses neither; ``per-voxel`` ignores ``paint_step``). ``closed`` is
    the closed-loop polarity convention baked into the volume's polarity channel (the ``paint`` and
    ``per-voxel`` builders carry it; ``reference`` omits polarity). ``device`` selects the compute
    backend (``auto`` uses the CUDA GPU when usable, else the multi-core CPU kernel; ``gpu`` forces
    a GPU and errors if none is usable; ``cpu`` forces the CPU). On a Mac with Apple silicon ``gpu``
    selects the Apple GPU, which runs the ``paint`` builder only, and ``auto`` stays on the CPU.
    ``precision`` selects the CUDA kernel precision (GPU only; the CPU tiers are always float64):
    ``mixed`` (default) runs the tricubic field interpolation in float32 and everything else
    (stepper, error control, accumulators) in float64; ``float64`` is the all-double reference;
    ``float32`` is the experimental fully-float32 paint variant. The Apple GPU computes in float32
    for ``mixed`` and ``float32`` and does not accept ``float64``.
    """

    builder: str = "paint"
    resolution_factor: int = 2
    supersample: int = 4
    paint_step: float = 0.5
    closed: str = "neutral"
    rtol: float = 1e-4
    cfl: float = 0.5
    max_steps: int = 10_000
    max_reversals: int = 8
    max_turn_angle: float = 45.0
    turn_guard_radius: float = 2.0
    turn_guard_weak_fraction: float = 1.0e-5
    min_turns: int = 1
    workers: int | None = None
    device: str = "auto"
    precision: str = "mixed"

    def __post_init__(self) -> None:
        _one_of(self.builder, VOLUME_BUILDERS, "builder")
        _one_of(self.closed, CLOSED_TREATMENTS, "closed")
        _require(
            self.resolution_factor >= 1,
            f"resolution_factor must be >= 1, got {self.resolution_factor}",
        )
        _require(self.supersample >= 1, f"supersample must be >= 1, got {self.supersample}")
        _require(self.paint_step > 0.0, f"paint_step must be > 0, got {self.paint_step}")
        _require(self.rtol > 0.0, f"rtol must be > 0, got {self.rtol}")
        _require(0.0 < self.cfl < 1.0, f"cfl must satisfy 0 < cfl < 1, got {self.cfl}")
        _require(self.max_steps > 0, f"max_steps must be > 0, got {self.max_steps}")
        _require(
            self.max_reversals >= 0,
            f"max_reversals must be >= 0 (0 disables the stall guard), got {self.max_reversals}",
        )
        _validate_turn_guard(
            self.max_turn_angle,
            self.turn_guard_radius,
            self.turn_guard_weak_fraction,
            self.min_turns,
        )
        _require(
            self.workers is None or self.workers >= 1,
            f"workers must be None or >= 1, got {self.workers}",
        )
        _one_of(self.device, DEVICE_MODES, "device")
        _one_of(self.precision, PRECISION_MODES, "precision")

    def to_provenance(self) -> dict[str, object]:
        return {
            "builder": self.builder,
            "resolution_factor": self.resolution_factor,
            "supersample": self.supersample,
            "paint_step": self.paint_step,
            "closed": self.closed,
            "rtol": self.rtol,
            "cfl": self.cfl,
            "max_steps": self.max_steps,
            "max_reversals": self.max_reversals,
            "max_turn_angle": self.max_turn_angle,
            "turn_guard_radius": self.turn_guard_radius,
            "turn_guard_weak_fraction": self.turn_guard_weak_fraction,
            "min_turns": self.min_turns,
            "workers": self.workers,
            "device": self.device,
            "precision": self.precision,
        }


#: Named ``(resolution_factor, supersample)`` bundles behind the CLI's ``--quality`` preset.
#: ``standard`` derives from :class:`VolumeConfig`, so the preset and the schema defaults cannot
#: drift apart; the preset is a CLI shorthand and never appears in provenance (the resolved
#: ``resolution_factor`` / ``supersample`` do).
QUALITY_PRESETS: dict[str, tuple[int, int]] = {
    "fast": (1, 2),
    "standard": (VolumeConfig.resolution_factor, VolumeConfig.supersample),
    "high": (3, 6),
}


@dataclass(frozen=True)
class CameraConfig:
    """The viewpoint: projection, sub-observer angles (deg), roll, field of view, and pixels.

    Angles are in **degrees** here (friendly at the CLI) and converted to the camera's radians/R☉
    convention at the pipeline edge. ``projection`` picks the orthographic or the perspective
    camera. ``None`` resolves by solution category (corona: orthographic; heliosphere:
    perspective), and a named ``instrument`` frame is always perspective. ``latitude`` is the
    sub-observer heliographic latitude. ``None`` resolves by category and projection (corona: 0,
    edge-on; heliosphere: 0 in perspective, 90 for the orthographic equatorial-plane overview).

    ``pixels`` is ``(height, width)`` to match the cameras. ``observer_distance`` is the synthetic
    observer's heliocentric distance in AU. It sets the perspective camera's position and the FITS
    observer distance for both cameras (the orthographic render is distance-free).

    The field of view has one setting per camera, each with its own unit:

    - ``fov``: the orthographic full width in R☉. ``None`` resolves by category (corona: the
      locked constant; heliosphere: derived from the resolved shell).
    - ``fov_deg``: the perspective full width in degrees, below 180: the plate scale times the
      width in pixels (the angle spanned under ARC). ``None`` resolves to
      the PUNCH (Polarimeter to Unify the Corona and Heliosphere) mosaic width for heliospheric
      solutions. A coronal perspective view must set it.

    ``projection_code`` is the perspective camera's zenithal projection (``arc`` or ``tan``,
    ``None`` resolving to ``arc``). ``reference_pixel`` is its 0-based ``(col, row)`` of Sun
    centre, row 0 at the top (``None``: the image centre). ``instrument`` names the
    :data:`CAMERA_INSTRUMENTS` frame that the CLI filled these fields from. It is kept for the
    provenance record.
    """

    longitude: float = 0.0
    latitude: float | None = None
    roll: float = 0.0
    fov: float | None = None
    pixels: tuple[int, int] = (1024, 1024)
    observer_distance: float = 1.0
    projection: str | None = None
    fov_deg: float | None = None
    projection_code: str | None = None
    reference_pixel: tuple[float, float] | None = None
    instrument: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "pixels", (int(self.pixels[0]), int(self.pixels[1])))
        if self.reference_pixel is not None:
            col, row = self.reference_pixel
            object.__setattr__(self, "reference_pixel", (float(col), float(row)))
        _require(self.fov is None or self.fov > 0.0, f"fov must be > 0 R_sun, got {self.fov}")
        _require(
            self.fov_deg is None or 0.0 < self.fov_deg < 180.0,
            f"fov_deg must be between 0 and 180 degrees, got {self.fov_deg}",
        )
        _require(
            self.pixels[0] > 0 and self.pixels[1] > 0,
            f"pixels must be positive, got {self.pixels}",
        )
        _require(
            self.observer_distance > 0.0,
            f"observer_distance must be > 0 AU, got {self.observer_distance}",
        )
        if self.projection is not None:
            _one_of(self.projection, CAMERA_PROJECTIONS, "projection")
        if self.projection_code is not None:
            _one_of(self.projection_code, PROJECTION_CODES, "projection_code")
        if self.instrument is not None:
            _one_of(self.instrument, tuple(CAMERA_INSTRUMENTS), "instrument")

    def to_provenance(self) -> dict[str, object]:
        return {
            "projection": self.projection,
            "longitude": self.longitude,
            "latitude": self.latitude,
            "roll": self.roll,
            "fov": self.fov,
            "fov_deg": self.fov_deg,
            "projection_code": self.projection_code,
            "reference_pixel": (
                list(self.reference_pixel) if self.reference_pixel is not None else None
            ),
            "instrument": self.instrument,
            "pixels": list(self.pixels),
            "observer_distance": self.observer_distance,
        }


@dataclass(frozen=True)
class CameraInstrument:
    """A named perspective frame: the geometry of one instrument's image product.

    Attributes
    ----------
    fov_deg
        Full angular width in degrees (the plate scale times the image width).
    pixels
        ``(height, width)`` in pixels.
    projection_code
        The zenithal projection, ``arc`` or ``tan``.
    reference_pixel
        0-based ``(col, row)`` of Sun centre, row 0 at the top.
    """

    fov_deg: float
    pixels: tuple[int, int]
    projection_code: str
    reference_pixel: tuple[float, float]


#: The instrument frames behind the CLI's ``--instrument``, from the instruments' FITS headers.
#: FITS counts ``CRPIX`` from 1 with rows from the bottom, so the 0-based top-down reference pixel
#: is ``(CRPIX1 - 1, height - CRPIX2)``.
#:
#: - PUNCH Level 3: the mosaics of the Wide Field Imagers and the Narrow Field Imager (NFI) use
#:   ``HPLN-ARC``, 0.0225 deg per pixel, 4096 x 4096, and ``CRPIX`` 2048.0. The NFI images use
#:   ``HPLN-AZP`` with ``PV2_1 = 0`` (which is TAN), 30 arcsec per pixel, 2048 x 2048, and
#:   ``CRPIX`` 1024.5.
#: - SDO/AIA: ``HPLN-TAN``, 4096 x 4096, 0.6 arcsec per pixel (the Level 1.5 scale).
#: - STEREO/EUVI: ``HPLN-TAN``, 2048 x 2048, 1.58777 arcsec per pixel on EUVI-A and 1.59 on
#:   EUVI-B.
#: - Solar Orbiter EUI Full Sun Imager (FSI), Level 2: ``HPLN-TAN``, 3040 x 3072 (width x height),
#:   4.44012 arcsec per pixel.
#:
#: The EUV frames are centred on the Sun; the instruments' own images are off-centre by their
#: pointing.
CAMERA_INSTRUMENTS: dict[str, CameraInstrument] = {
    "punch-mosaic": CameraInstrument(
        fov_deg=4096 * 0.0225,
        pixels=(4096, 4096),
        projection_code="arc",
        reference_pixel=(2047.0, 2048.0),
    ),
    "punch-nfi": CameraInstrument(
        fov_deg=2048 * 30.0 / 3600.0,
        pixels=(2048, 2048),
        projection_code="tan",
        reference_pixel=(1023.5, 1023.5),
    ),
    "aia": CameraInstrument(
        fov_deg=4096 * 0.6 / 3600.0,
        pixels=(4096, 4096),
        projection_code="tan",
        reference_pixel=(2047.5, 2047.5),
    ),
    "euvi-a": CameraInstrument(
        fov_deg=2048 * 1.58777 / 3600.0,
        pixels=(2048, 2048),
        projection_code="tan",
        reference_pixel=(1023.5, 1023.5),
    ),
    "euvi-b": CameraInstrument(
        fov_deg=2048 * 1.59 / 3600.0,
        pixels=(2048, 2048),
        projection_code="tan",
        reference_pixel=(1023.5, 1023.5),
    ),
    "eui-fsi": CameraInstrument(
        fov_deg=3040 * 4.44012 / 3600.0,
        pixels=(3072, 3040),
        projection_code="tan",
        reference_pixel=(1519.5, 1535.5),
    ),
}


@dataclass(frozen=True)
class ThomsonConfig:
    """The optional Thomson/pB radiometric weighting, present only when it is wanted.

    A composable factor on an axis orthogonal to the geometric preset: its presence in a
    :class:`WeightingConfig` turns the weighting on. ``mode`` picks total-brightness (``K``) or
    polarized (``pB``) emphasis; ``u`` is the limb darkening and ``crossover`` the closed-form →
    asymptotic coefficient radius (R☉), both exposed as parameters with physical defaults.
    """

    mode: str = "K"
    u: float = 0.6
    crossover: float = 10.0

    def __post_init__(self) -> None:
        _one_of(self.mode, THOMSON_MODES, "thomson mode")
        _require(0.0 <= self.u <= 1.0, f"thomson u must be in [0, 1], got {self.u}")
        _require(self.crossover > 0.0, f"thomson crossover must be > 0 R_sun, got {self.crossover}")

    def to_provenance(self) -> dict[str, object]:
        return {"mode": self.mode, "u": self.u, "crossover": self.crossover}


@dataclass(frozen=True)
class WeightingConfig:
    """The LOS depth weighting: a geometric preset, with an optional Thomson/pB weighting.

    ``thomson`` is ``None`` by default (the geometric preset alone). A :class:`ThomsonConfig` turns
    on the radiometric weighting as a composable factor multiplied into the render's weighted
    average: an independent axis that leaves the geometric depth colour and coverage untouched.
    """

    preset: str = "large-fov"
    thomson: ThomsonConfig | None = None

    def __post_init__(self) -> None:
        _one_of(self.preset, WEIGHTING_PRESETS, "preset")

    def to_provenance(self) -> dict[str, object]:
        return {
            "preset": self.preset,
            "thomson": self.thomson.to_provenance() if self.thomson is not None else None,
        }


@dataclass(frozen=True)
class RenderConfig:
    """The LOS render knobs: display reconstruction, occultation, clamp, and sampling.

    Defaults mirror :func:`qorona.render.los.render` exactly. ``disk_tone`` and ``disk_desat``
    shape the ``composite`` occultation mode's disk layer (its brightness relative to the inner
    corona and its desaturation) and are ignored by the other modes. ``workers`` maps to the
    render's numba thread count (``None`` = all cores). ``device`` selects the compute backend
    (``auto`` prefers the GPU when usable; ``gpu`` demands one and errors if none is usable; ``cpu``
    forces the CPU) and ``precision`` the CUDA kernel tier (``mixed`` samples in float32 and
    accumulates in float64; ``float64`` is the all-double reference; ``float32`` is accepted as
    an alias of ``mixed``). ``None`` on ``step`` or ``r_occult`` resolves by solution category
    (corona: the locked constant; heliosphere: derived from the resolved shell). ``open_opacity``
    fades the open field: ``1`` is the plain render and ``0`` keeps the closed field only.
    """

    display: str = "balanced"
    occult: str = "eclipse"
    r_occult: float | None = None
    occult_softness: float = 0.03
    disk_tone: float = 0.8
    disk_desat: float = 0.4
    clamp: tuple[float, float] = (_LOG_FLOOR, 7.0)
    floor: bool = True
    step: float | None = None
    percentiles: tuple[float, float] = (1.0, 99.5)
    polarity_mode: str = "none"
    open_opacity: float = 1.0
    workers: int | None = None
    device: str = "auto"
    precision: str = "mixed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "clamp", (float(self.clamp[0]), float(self.clamp[1])))
        object.__setattr__(
            self, "percentiles", (float(self.percentiles[0]), float(self.percentiles[1]))
        )
        _one_of(self.display, DISPLAY_MODES, "display")
        _one_of(self.occult, OCCULT_MODES, "occult")
        _one_of(self.polarity_mode, POLARITY_MODES, "polarity_mode")
        _require(
            0.0 <= self.open_opacity <= 1.0,
            f"open_opacity must be in [0, 1], got {self.open_opacity}",
        )
        _require(
            self.r_occult is None or self.r_occult > 0.0,
            f"r_occult must be > 0 R_sun, got {self.r_occult}",
        )
        _require(
            self.occult_softness >= 0.0, f"occult_softness must be >= 0, got {self.occult_softness}"
        )
        _require(self.disk_tone > 0.0, f"disk_tone must be > 0, got {self.disk_tone}")
        _require(
            0.0 <= self.disk_desat <= 1.0, f"disk_desat must be in [0, 1], got {self.disk_desat}"
        )
        _require(
            self.clamp[0] < self.clamp[1],
            f"clamp must be (low, high) with low < high, got {self.clamp}",
        )
        _require(self.step is None or self.step > 0.0, f"step must be > 0 R_sun, got {self.step}")
        low, high = self.percentiles
        _require(
            0.0 <= low < high <= 100.0,
            f"percentiles must satisfy 0 <= low < high <= 100, got {self.percentiles}",
        )
        _require(
            self.workers is None or self.workers >= 1,
            f"workers must be None or >= 1, got {self.workers}",
        )
        _one_of(self.device, DEVICE_MODES, "device")
        _one_of(self.precision, PRECISION_MODES, "precision")

    def to_provenance(self) -> dict[str, object]:
        return {
            "display": self.display,
            "occult": self.occult,
            "r_occult": self.r_occult,
            "occult_softness": self.occult_softness,
            "disk_tone": self.disk_tone,
            "disk_desat": self.disk_desat,
            "clamp": list(self.clamp),
            "floor": self.floor,
            "step": self.step,
            "percentiles": list(self.percentiles),
            "polarity_mode": self.polarity_mode,
            "open_opacity": self.open_opacity,
            "workers": self.workers,
            "device": self.device,
            "precision": self.precision,
        }


@dataclass(frozen=True)
class QMapConfig:
    """The Q-map product: a signed-log-Q⊥ shell sliced from the cached Q⊥ volume.

    ``radius`` (R☉) is the shell radius (``None`` resolves by solution category: corona: the locked
    constant; heliosphere: derived from the resolved shell); ``n_theta``/``n_phi`` the
    longitude/latitude sample grid; ``slog_max`` the colour ceiling (``None`` →
    :data:`~qorona.render.shell.DEFAULT_SLOG_MAX`); ``export_formats`` lists the data sidecars
    written beside the figure, drawn from the Q-map's own :data:`QMAP_EXPORT_FORMATS` (currently
    ``"npz"``, the raw shell arrays).
    """

    radius: float | None = None
    n_theta: int = 720
    n_phi: int = 1440
    slog_max: float | None = None
    export_formats: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(
            self.radius is None or self.radius > 0.0, f"radius must be positive, got {self.radius}"
        )
        _require(
            self.n_theta > 0 and self.n_phi > 0,
            f"resolution must be positive, got {self.n_theta}x{self.n_phi}",
        )
        _require(
            self.slog_max is None or self.slog_max > 0.0,
            f"slog_max must be positive, got {self.slog_max}",
        )
        object.__setattr__(self, "export_formats", tuple(self.export_formats))
        for fmt in self.export_formats:
            _one_of(fmt, QMAP_EXPORT_FORMATS, "export format")

    def to_provenance(self) -> dict[str, object]:
        return {
            "radius": self.radius,
            "resolution": f"{self.n_theta}x{self.n_phi}",
            "slog_max": self.slog_max,
            "export_formats": list(self.export_formats),
        }


@dataclass(frozen=True)
class FieldLinesConfig:
    """The field-line view: how lines are seeded, drawn, and coloured, plus the tracer knobs.

    The viewpoint-independent inputs to the field-line render (the camera is a separate config, as
    for the Q⊥ render). Defaults give the eclipse-photograph look: ``limb`` seeding (a limb ring for
    the open fan plus short front-side loops), ``polarity`` colouring (open lines by inner-foot
    ``B·r̂`` sign, closed loops neutral grey), and a ``B_r`` magnetogram disk. The three tracer knobs
    (``rtol`` / ``cfl`` / ``max_steps``) mirror
    :class:`VolumeConfig`, since both drive the same DOPRI5 integrator.
    """

    seeding: str = "limb"
    n_seeds: int = 1500
    limb_seeds: int = 375
    front_loop_length: float = 1.2
    colour: str = "polarity"
    magnetogram: bool = True
    show: str = "all"
    line_width: float = 1.5
    depth_fade: float = 0.4
    rtol: float = 1e-4
    cfl: float = 0.5
    max_steps: int = 10_000
    max_turn_angle: float = 45.0
    turn_guard_radius: float = 2.0
    turn_guard_weak_fraction: float = 1.0e-5
    min_turns: int = 3
    workers: int | None = None

    def __post_init__(self) -> None:
        _one_of(self.seeding, FIELDLINE_SEEDING, "seeding")
        _one_of(self.colour, FIELDLINE_COLOUR, "colour")
        _one_of(self.show, FIELDLINE_SHOW, "show")
        _require(self.n_seeds >= 1, f"n_seeds must be >= 1, got {self.n_seeds}")
        _require(self.limb_seeds >= 0, f"limb_seeds must be >= 0, got {self.limb_seeds}")
        _require(
            self.front_loop_length > 0.0,
            f"front_loop_length must be > 0, got {self.front_loop_length}",
        )
        _require(self.line_width > 0.0, f"line_width must be > 0, got {self.line_width}")
        _require(
            0.0 <= self.depth_fade <= 1.0, f"depth_fade must be in [0, 1], got {self.depth_fade}"
        )
        _require(self.rtol > 0.0, f"rtol must be > 0, got {self.rtol}")
        _require(0.0 < self.cfl < 1.0, f"cfl must satisfy 0 < cfl < 1, got {self.cfl}")
        _require(self.max_steps > 0, f"max_steps must be > 0, got {self.max_steps}")
        _validate_turn_guard(
            self.max_turn_angle,
            self.turn_guard_radius,
            self.turn_guard_weak_fraction,
            self.min_turns,
        )
        _require(
            self.workers is None or self.workers >= 1,
            f"workers must be None or >= 1, got {self.workers}",
        )

    def to_provenance(self) -> dict[str, object]:
        return {
            "seeding": self.seeding,
            "n_seeds": self.n_seeds,
            "limb_seeds": self.limb_seeds,
            "front_loop_length": self.front_loop_length,
            "colour": self.colour,
            "magnetogram": self.magnetogram,
            "show": self.show,
            "line_width": self.line_width,
            "depth_fade": self.depth_fade,
            "rtol": self.rtol,
            "cfl": self.cfl,
            "max_steps": self.max_steps,
            "max_turn_angle": self.max_turn_angle,
            "turn_guard_radius": self.turn_guard_radius,
            "turn_guard_weak_fraction": self.turn_guard_weak_fraction,
            "min_turns": self.min_turns,
            "workers": self.workers,
        }


@dataclass(frozen=True)
class ExportConfig:
    """The field-line export: the seed grid and the tracer knobs.

    Drives ``export-lines``, which traces a bundle of field lines and writes the polylines to a
    file. Seeds sit on a uniform longitude/latitude grid
    (:func:`~qorona.trace.lonlat_seeds`) on the sphere of ``seed_radius`` (``None`` means the
    field's inner boundary). The tracer knobs are the same as :class:`FieldLinesConfig`.
    """

    n_theta: int = 100
    n_phi: int = 100
    seed_radius: float | None = None
    rtol: float = 1e-4
    cfl: float = 0.5
    max_steps: int = 10_000
    max_turn_angle: float = 45.0
    turn_guard_radius: float = 2.0
    turn_guard_weak_fraction: float = 1.0e-5
    min_turns: int = 3
    workers: int | None = None

    def __post_init__(self) -> None:
        _require(self.n_theta >= 1, f"n_theta must be >= 1, got {self.n_theta}")
        _require(self.n_phi >= 1, f"n_phi must be >= 1, got {self.n_phi}")
        _require(
            self.seed_radius is None or self.seed_radius > 0.0,
            f"seed_radius must be None or > 0, got {self.seed_radius}",
        )
        _require(self.rtol > 0.0, f"rtol must be > 0, got {self.rtol}")
        _require(0.0 < self.cfl < 1.0, f"cfl must satisfy 0 < cfl < 1, got {self.cfl}")
        _require(self.max_steps > 0, f"max_steps must be > 0, got {self.max_steps}")
        _validate_turn_guard(
            self.max_turn_angle,
            self.turn_guard_radius,
            self.turn_guard_weak_fraction,
            self.min_turns,
        )
        _require(
            self.workers is None or self.workers >= 1,
            f"workers must be None or >= 1, got {self.workers}",
        )

    def to_provenance(self) -> dict[str, object]:
        return {
            "n_theta": self.n_theta,
            "n_phi": self.n_phi,
            "seed_radius": self.seed_radius,
            "rtol": self.rtol,
            "cfl": self.cfl,
            "max_steps": self.max_steps,
            "max_turn_angle": self.max_turn_angle,
            "turn_guard_radius": self.turn_guard_radius,
            "turn_guard_weak_fraction": self.turn_guard_weak_fraction,
            "min_turns": self.min_turns,
            "workers": self.workers,
        }


@dataclass(frozen=True)
class BrightnessConfig:
    """The white-light / polarized-brightness (pB) render: component, display stages, and knobs.

    The viewpoint-independent inputs to the standalone brightness product (the camera is a separate
    config, as for the Q⊥ render). ``component`` selects the polarized brightness ``pB`` (the
    default, the reference target) or the total white-light brightness. The selected component is
    finished by two display stages, applied in order: the ``vignette`` treatment (``"newkirk"``
    divides by the brightness of the smooth Newkirk background corona; ``"adaptive"``
    self-calibrates the same curve family to the image's own falloff and amplifies its structure,
    for coronae whose stratification departs from the Newkirk profile; ``"wow"`` whitens the raw
    frame's wavelet spectrum, which flattens the falloff along the way, and needs the optional
    sunkit-image and watroo packages; ``"none"`` keeps the raw falloff) and the optional ``mgn``
    local fine-structure enhancement (calibrated for the steep-gradient pB frame;
    on the total frame it still runs but is less physically meaningful). ``u`` and ``crossover``
    are the Thomson coefficient knobs, ``scaling`` / ``percentiles`` the display stretch; the
    line-of-sight ``step`` and the occultation triple mirror :class:`RenderConfig`. ``None`` on
    ``step`` or ``r_occult`` resolves by solution category (corona: the locked constant, the WL
    occulter edge sitting just above the limb so the overwhelming near-limb ring does not eat the
    stretch; heliosphere: derived from the resolved shell). ``scaling`` defaults to ``None`` and
    resolves to ``"log"`` only for the raw
    falloff (``vignette="none"`` without ``mgn``), else ``"linear"`` (the detrended frames are
    already flat). ``percentiles`` default to ``(1, 99.5)``, which clips isolated bright spots;
    ``(0, 100)`` gives the full range (a global min/max stretch).

    ``brightness_scale`` picks the frames' units. ``"auto"`` gives absolute frames in mean solar
    brightness when the reader knows the density's physical unit, and relative frames otherwise.
    ``"relative"`` always gives relative frames.

    ``punch_l3`` applies the PUNCH Level 3 background treatment (:mod:`qorona.radiation.punch_l3`).
    The display is then the PUNCH quicklook stretch (``scaling="gamma"``), with no vignette and no
    MGN.
    """

    component: str = "polarized"
    vignette: str = "newkirk"
    mgn: bool = False
    u: float = 0.6
    crossover: float = 10.0
    step: float | None = None
    occult: str = "eclipse"
    r_occult: float | None = None
    occult_softness: float = 0.03
    scaling: str | None = None
    percentiles: tuple[float, float] = (1.0, 99.5)
    brightness_scale: str = "auto"
    workers: int | None = None
    punch_l3: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "percentiles", (float(self.percentiles[0]), float(self.percentiles[1]))
        )
        if self.punch_l3:
            _require(
                self.vignette == "none" and not self.mgn,
                "the PUNCH Level 3 treatment uses the PUNCH quicklook display; set vignette "
                "'none' and mgn off",
            )
            _require(
                self.scaling in (None, "gamma"),
                f"the PUNCH Level 3 treatment uses the gamma stretch, got scaling {self.scaling!r}",
            )
            object.__setattr__(self, "scaling", "gamma")
        _one_of(self.component, BRIGHTNESS_COMPONENTS, "component")
        _one_of(self.brightness_scale, BRIGHTNESS_SCALES, "brightness_scale")
        _one_of(self.vignette, BRIGHTNESS_VIGNETTES, "vignette")
        _one_of(self.occult, BRIGHTNESS_OCCULT_MODES, "occult")
        scaling = self.scaling
        if scaling is None:
            scaling = "log" if (self.vignette == "none" and not self.mgn) else "linear"
            object.__setattr__(self, "scaling", scaling)
        if not self.punch_l3:
            _one_of(scaling, BRIGHTNESS_SCALINGS, "scaling")
        _require(0.0 <= self.u <= 1.0, f"limb darkening u must be in [0, 1], got {self.u}")
        _require(self.crossover > 0.0, f"crossover must be > 0 R_sun, got {self.crossover}")
        _require(self.step is None or self.step > 0.0, f"step must be > 0 R_sun, got {self.step}")
        _require(
            self.r_occult is None or self.r_occult > 0.0,
            f"r_occult must be > 0 R_sun, got {self.r_occult}",
        )
        _require(
            self.occult_softness >= 0.0, f"occult_softness must be >= 0, got {self.occult_softness}"
        )
        low, high = self.percentiles
        _require(
            0.0 <= low < high <= 100.0,
            f"percentiles must satisfy 0 <= low < high <= 100, got {self.percentiles}",
        )
        _require(
            self.workers is None or self.workers >= 1,
            f"workers must be None or >= 1, got {self.workers}",
        )

    def to_provenance(self) -> dict[str, object]:
        return {
            "component": self.component,
            "vignette": self.vignette,
            "mgn": self.mgn,
            "u": self.u,
            "crossover": self.crossover,
            "step": self.step,
            "occult": self.occult,
            "r_occult": self.r_occult,
            "occult_softness": self.occult_softness,
            "scaling": self.scaling,
            "percentiles": list(self.percentiles),
            "brightness_scale": self.brightness_scale,
            "workers": self.workers,
            "punch_l3": self.punch_l3,
        }


@dataclass(frozen=True)
class EuvConfig:
    """The synthetic EUV render: channels, atomic recipe, line-of-sight knobs, and display.

    ``channels`` names the channels of one instrument (for example ``("aia-171", "aia-193")``);
    they share one march. ``abundances`` picks the response tables' abundance set. ``step`` is
    the line-of-sight step (R☉) and ``absorption`` the foreground absorption by H I, He I and
    He II. ``tr_temperature`` is the run's transition-region broadening temperature (K): the
    emission is divided by its broadening factor. ``tr_correction`` off renders without the
    correction. With the correction on, a solution that includes the transition region needs a
    known ``tr_temperature`` (from this field or from the solution's own record).

    The display is ``log₁₀`` of the channel unit on a fixed range: the channel's default, the
    ``display_range`` ``(low, high)`` in the channel unit, or, with ``auto_range``, the 0.5 and
    99.9 percentiles of the frame. ``colorbar`` adds a colour bar beside the image.
    """

    channels: tuple[str, ...]
    abundances: str = "coronal-2021"
    step: float = EUV_STEP
    absorption: bool = True
    tr_temperature: float | None = None
    tr_correction: bool = True
    display_range: tuple[float, float] | None = None
    auto_range: bool = False
    colorbar: bool = True
    workers: int | None = None

    def __post_init__(self) -> None:
        from qorona.radiation.response import ABUNDANCE_SETS, CHANNELS

        object.__setattr__(self, "channels", tuple(self.channels))
        _require(len(self.channels) > 0, "name at least one EUV channel")
        for channel in self.channels:
            _one_of(channel, tuple(CHANNELS), "EUV channel")
        _require(
            len(set(self.channels)) == len(self.channels),
            f"give each EUV channel only once, got {', '.join(self.channels)}",
        )
        observers = {CHANNELS[channel].observer for channel in self.channels}
        _require(
            len(observers) == 1,
            f"the channels {', '.join(self.channels)} belong to different instruments; "
            "render each instrument separately",
        )
        _one_of(self.abundances, ABUNDANCE_SETS, "abundance set")
        _require(self.step > 0.0, f"step must be > 0 R_sun, got {self.step}")
        _require(
            self.tr_temperature is None or self.tr_temperature > 0.0,
            f"the transition-region broadening temperature must be > 0 K, got "
            f"{self.tr_temperature}",
        )
        if self.display_range is not None:
            low, high = (float(v) for v in self.display_range)
            object.__setattr__(self, "display_range", (low, high))
            _require(
                0.0 < low < high,
                f"the display range needs 0 < low < high, got {self.display_range}",
            )
            _require(not self.auto_range, "choose either a display range or the auto range")
        _require(
            self.workers is None or self.workers >= 1,
            f"workers must be None or >= 1, got {self.workers}",
        )

    def to_provenance(self) -> dict[str, object]:
        return {
            "channels": list(self.channels),
            "abundances": self.abundances,
            "step": self.step,
            "absorption": self.absorption,
            "tr_temperature": self.tr_temperature,
            "tr_correction": self.tr_correction,
            "display_range": (list(self.display_range) if self.display_range is not None else None),
            "auto_range": self.auto_range,
            "colorbar": self.colorbar,
            "workers": self.workers,
        }


@dataclass(frozen=True)
class OutputConfig:
    """Where the image is written, how it is annotated, and which data sidecars to export.

    The colour PNG is the headline product; the grayscale measurement image is opt-in. The on-image
    provenance stamp is on by default and bypassed with ``annotate=False``; ``annotate_content``
    selects what it says: the ``"full"`` provenance block or just the ``"date"`` (observation date
    and time). ``export_formats`` lists the data sidecars to write beside the image: the
    dependency-free ``"npz"`` (the brightness products write the raw frames + image coordinates
    there, in R☉ or, for the perspective camera, in degrees), the WCS-registered ``"fits"``, and
    the field-line view's ``"sunjson"`` (the drawn bundle for JHelioviewer, written as a
    ``.json``).
    """

    path: Path
    save_grayscale: bool = False
    annotate: bool = True
    annotate_position: str = "bottom-left"
    annotate_content: str = "full"
    export_formats: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "export_formats", tuple(self.export_formats))
        _one_of(self.annotate_position, ANNOTATE_POSITIONS, "annotate_position")
        _one_of(self.annotate_content, ANNOTATE_CONTENTS, "annotate_content")
        for fmt in self.export_formats:
            _one_of(fmt, EXPORT_FORMATS, "export format")

    def grayscale_path(self) -> Path:
        """Return the companion grayscale PNG path (``<stem>_grayscale<suffix>``)."""
        return self.path.with_name(f"{self.path.stem}_grayscale{self.path.suffix}")

    def export_path(self, fmt: str) -> Path:
        """Return the data-sidecar path for ``fmt`` (``<stem>.<ext>`` beside the image)."""
        return self.path.with_suffix(f".{_EXPORT_SUFFIXES.get(fmt, fmt)}")

    def to_provenance(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "save_grayscale": self.save_grayscale,
            "annotate": self.annotate,
            "annotate_position": self.annotate_position,
            "annotate_content": self.annotate_content,
            "export_formats": list(self.export_formats),
        }


@dataclass(frozen=True)
class MovieConfig:
    """A rotation movie: the file, the frames of one turn, the frame rate, and the kept frames.

    Frame ``k`` views the camera longitude ``start - k · 360/frames`` (mod 360), for ``k = 0`` to
    ``frames - 1``. The longitude decreases, the direction in which the Sun turns under a fixed
    observer. No frame sits at 360°, so the movie loops without a repeated frame. ``path`` is the
    movie, a ``.mp4`` or a ``.gif`` (:data:`MOVIE_FORMATS`). ``keep_frames`` is a directory that
    keeps the PNG frames; ``None`` writes them to a temporary directory.
    """

    path: Path
    frames: int = 72
    fps: float = 12.0
    keep_frames: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if self.keep_frames is not None:
            object.__setattr__(self, "keep_frames", Path(self.keep_frames))
        _one_of(self.path.suffix.lower().lstrip("."), MOVIE_FORMATS, "movie format")
        _require(self.frames >= 2, f"frames must be at least 2, got {self.frames}")
        _require(self.fps > 0.0, f"fps must be positive, got {self.fps:g}")

    @property
    def step(self) -> float:
        """The decrease of the camera longitude from one frame to the next, in degrees."""
        return 360.0 / self.frames

    def longitudes(self, start: float) -> list[float]:
        """Return the camera longitude of each frame, in degrees in ``[0, 360)``."""
        return [(start - index * self.step) % 360.0 for index in range(self.frames)]

    def to_provenance(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "format": self.path.suffix.lower().lstrip("."),
            "frames": self.frames,
            "step_deg": self.step,
            "fps": self.fps,
            "duration_s": self.frames / self.fps,
            "keep_frames": None if self.keep_frames is None else str(self.keep_frames),
        }


@dataclass(frozen=True)
class RunConfig:
    """The whole-pipeline configuration: the one-shot ``run`` path composes every sub-config.

    ``workers`` is the single top-level thread-count knob :func:`qorona.pipeline.run` fans out to
    both the volume build and the render; ``device`` fans out the same way, except that ``gpu`` on
    a Mac with Apple silicon builds the volume on the Apple GPU and renders on the CPU; ``version``
    records the Qorona version that produced the run.
    """

    input: InputConfig
    grid: GridConfig
    volume: VolumeConfig
    camera: CameraConfig
    weighting: WeightingConfig
    render: RenderConfig
    output: OutputConfig
    version: str = __version__
    workers: int | None = None
    device: str = "auto"

    def to_provenance(self) -> dict[str, object]:
        """Return the nested, JSON-safe provenance mapping (the pipeline augments it with the
        derived CR/JD, the input content hash, the field normalization, and the run metrics)."""
        return {
            "input": self.input.to_provenance(),
            "grid": self.grid.to_provenance(),
            "volume": self.volume.to_provenance(),
            "camera": self.camera.to_provenance(),
            "weighting": self.weighting.to_provenance(),
            "render": self.render.to_provenance(),
            "output": self.output.to_provenance(),
            "version": self.version,
            "workers": self.workers,
            "device": self.device,
        }
