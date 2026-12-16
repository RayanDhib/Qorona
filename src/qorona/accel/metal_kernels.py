"""The Apple GPU tier of the Q⊥ volume build: kernel source, parameter block and pass launches.

The kernels are Metal Shading Language source in ``metal_kernels.metal``: the image of the numba
kernels of :mod:`qorona.accel.kernels` for the Apple GPU. Metal has no double precision, so the tier
runs in float32. The numerical method is the same, and the result agrees with the float64 CPU tier
to a measured tolerance, not bit for bit.

Three kernels make a volume, and :class:`VolumeBuild` launches them in this order:

1. ``boundary_maps`` transports the deviation vectors along the line through each boundary seed and
   writes log₁₀ Q⊥ of that line.
2. ``paint_lines`` traces each seed to its two feet, reads the boundary maps there for the value of
   the line, and adds the value to each voxel that the line crosses.
3. ``voxel_means`` turns the sums of each voxel into log₁₀ of the mean Q⊥ and the polarity sign.

The loader writes the tableau of the integrator, the constants of the step controller, the numerical
floors, the end codes and the ghost width into the source from their Python definitions, so each
constant has one definition.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Sequence
from importlib import resources

import numpy as np

from qorona.accel import JitField, JitGrid
from qorona.accel.metal import MetalSession
from qorona.resample.grid import GHOST
from qorona.squashing.transport import _ATOL_DEV
from qorona.trace.fieldline import Endpoint
from qorona.trace.integrator import (
    _A,
    _ALPHA,
    _ATOL_POS,
    _B,
    _BETA,
    _DENSE_P,
    _E,
    _ERR_PREV_FLOOR,
    _H_MIN_FRACTION,
    _MAX_FACTOR,
    _MIN_FACTOR,
    _SAFETY,
)

__all__ = ["VolumeBuild", "check_kernels", "kernel_source"]

_SOURCE_FILE = "metal_kernels.metal"
_MARKER = "//@GENERATED@"
_KERNELS = ("boundary_maps", "paint_lines", "voxel_means")

#: The parameter block of the kernels: ``(name, Metal type)`` in order. The Metal struct and the
#: NumPy record that fills it both come from this list, so the two layouts are the same. Each type
#: has four bytes, so the block has no padding.
_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("base", "uint"),  # index of the first line, or voxel, of a launch
    # The field: its kind (0 gridded, 1 analytic dipole), its grid and its radial law.
    ("field_kind", "int"),
    ("n_r", "int"),
    ("n_theta", "int"),
    ("n_phi", "int"),
    ("spacing", "int"),
    ("r_inner", "float"),
    ("r_outer", "float"),
    ("exponent", "float"),
    ("moment", "float"),
    ("background", "float"),
    ("char_const", "float"),
    ("cos_theta_min", "float"),
    ("cos_theta_max", "float"),
    # The step control and the guards.
    ("rtol", "float"),
    ("cfl", "float"),
    ("max_steps", "int"),
    ("max_reversals", "int"),
    ("turn_min", "int"),
    ("turn_cos", "float"),
    ("turn_radius", "float"),
    ("weak_threshold", "float"),
    # The paint: the volume grid, the boundary maps and the voxel runs.
    ("paint_step", "float"),
    ("volume_n_r", "int"),
    ("volume_n_theta", "int"),
    ("volume_n_phi", "int"),
    ("volume_spacing", "int"),
    ("volume_r_inner", "float"),
    ("volume_r_outer", "float"),
    ("volume_exponent", "float"),
    ("map_n_theta", "int"),
    ("map_n_phi", "int"),
    ("max_deposits", "int"),
    ("closed_dominant", "int"),
)
_NUMPY_TYPES = {"uint": np.uint32, "int": np.int32, "float": np.float32}
_PARAMETER_DTYPE = np.dtype([(name, _NUMPY_TYPES[kind]) for name, kind in _PARAMETERS])

#: The most lines of one kernel launch. Each line is one GPU thread. The size bounds the buffer of
#: voxel runs (one row for each line of a launch) and sets the step of the progress bar.
_LINES_PER_LAUNCH = 32_768
#: The fewest lines of one launch. The voxel-run buffer does not shrink below this many rows.
_MIN_LINES_PER_LAUNCH = 1_024
#: The most voxels of one launch of the voxel-mean kernel.
_VOXELS_PER_LAUNCH = 1 << 23
#: The time that one launch aims to stay below, in seconds. The launch size halves after a longer
#: launch and doubles after a launch of less than a quarter of it, so a slow GPU or a field with
#: long lines does not hold the device (and the display that shares it) for long.
_LAUNCH_SECONDS = 0.25

#: Bytes of one line in the ``line_info`` record of the paint kernel.
_LINE_INFO_BYTES = 4


def _literal(value: float) -> str:
    """Return a Metal literal that gives the float32 nearest to ``value``."""
    return f"{float(np.float32(value))!r}f"


def _table(name: str, values: np.ndarray) -> str:
    """Return the Metal definition of a constant float table, flattened in C order."""
    items = ", ".join(_literal(value) for value in np.asarray(values, dtype=np.float64).ravel())
    return f"constant float {name}[{values.size}] = {{ {items} }};"


@functools.cache
def kernel_source() -> str:
    """Return the Metal source of the kernels, with the constants and the parameter block."""
    # The kernels index the tableau as RK_A[stage * 6 + j] and RK_P[stage * 4 + power].
    if _A.shape != (6, 6) or _DENSE_P.shape != (7, 4):
        raise RuntimeError("the Metal kernels expect a 7-stage tableau with a quartic dense output")
    template = resources.files("qorona.accel").joinpath(_SOURCE_FILE).read_text(encoding="utf-8")
    if template.count(_MARKER) != 1:
        raise RuntimeError(f"{_SOURCE_FILE} must hold the marker {_MARKER} once")
    generated = [
        _table("RK_A", _A),
        _table("RK_B", _B),
        _table("RK_E", _E),
        _table("RK_P", _DENSE_P),
        f"constant float SAFETY = {_literal(_SAFETY)};",
        f"constant float NEG_ALPHA = {_literal(-_ALPHA)};",
        f"constant float BETA = {_literal(_BETA)};",
        f"constant float MIN_FACTOR = {_literal(_MIN_FACTOR)};",
        f"constant float MAX_FACTOR = {_literal(_MAX_FACTOR)};",
        f"constant float ERR_FLOOR = {_literal(_ERR_PREV_FLOOR)};",
        f"constant float H_MIN_FRACTION = {_literal(_H_MIN_FRACTION)};",
        f"constant float ATOL_POS = {_literal(_ATOL_POS)};",
        f"constant float ATOL_DEV = {_literal(_ATOL_DEV)};",
        f"constant int GHOST = {GHOST};",
        *(f"constant int END_{end.name} = {int(end)};" for end in Endpoint),
        "struct Params {",
        *(f"    {kind} {name};" for name, kind in _PARAMETERS),
        "};",
    ]
    return template.replace(_MARKER, "\n".join(generated))


def check_kernels() -> None:
    """Build the kernels on the Apple GPU of this machine and release them.

    Raises
    ------
    MetalError
        If a kernel does not build.
    """
    with MetalSession(kernel_source(), _KERNELS):
        pass


class VolumeBuild:
    """One Q⊥ volume build on the Apple GPU: the compiled kernels, the field and the buffers.

    Use it as a context manager and call :meth:`squash`, :meth:`paint` and :meth:`voxel_means` in
    this order. The exit releases the device memory.

    Parameters
    ----------
    fld
        The kernel payload of the field. The kernels read its grid as float32.
    rtol, cfl, max_steps
        Step control of the integrator.
    max_reversals
        Stall guard: the number of turns above 90° that stops a line (0 disables the guard).
    turn_cos, turn_radius, weak_threshold, turn_min
        Sharp-turn guard: the cosine of the turn angle, the radius above which the guard applies,
        the absolute field strength below which a turn counts, and the number of such turns that
        stops a line. ``weak_threshold`` 0 disables the guard.
    """

    def __init__(
        self,
        fld: JitField,
        *,
        rtol: float,
        cfl: float,
        max_steps: int,
        max_reversals: int,
        turn_cos: float,
        turn_radius: float,
        weak_threshold: float,
        turn_min: int,
    ) -> None:
        block = np.zeros((), dtype=_PARAMETER_DTYPE)
        block["field_kind"] = fld.kind
        block["n_r"] = fld.n_r
        block["n_theta"] = fld.n_theta
        block["n_phi"] = fld.n_phi
        block["spacing"] = fld.spacing_code
        block["r_inner"] = fld.r_inner
        block["r_outer"] = fld.r_outer
        block["exponent"] = fld.exponent
        block["moment"] = fld.moment
        block["background"] = fld.background
        block["char_const"] = fld.char_const
        block["cos_theta_min"] = fld.cos_theta_min
        block["cos_theta_max"] = fld.cos_theta_max
        block["rtol"] = rtol
        block["cfl"] = cfl
        block["max_steps"] = max_steps
        block["max_reversals"] = max_reversals
        block["turn_min"] = turn_min
        block["turn_cos"] = turn_cos
        block["turn_radius"] = turn_radius
        block["weak_threshold"] = weak_threshold
        self._parameters = block
        self._n_lines = 0
        self._n_voxels = 0
        self._seeds: int | None = None
        self._maps: int | None = None
        self._sum_q: int | None = None
        self._count: int | None = None
        self._sum_pol: int | None = None
        self._field_bytes = 4 * fld.b_padded.size
        self._session = MetalSession(kernel_source(), _KERNELS)
        try:
            self._field = self._upload(fld.b_padded, np.float32)
        except BaseException:
            self._session.close()
            raise

    def __enter__(self) -> VolumeBuild:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the device memory of the build."""
        self._session.close()

    def _upload(self, array: np.ndarray, dtype: type[np.generic]) -> int:
        """Return a new buffer that holds ``array`` converted to ``dtype``."""
        buffer = self._session.zeros(array.size * np.dtype(dtype).itemsize)
        target = self._session.view(buffer, dtype, array.size).reshape(array.shape)
        np.copyto(target, array, casting="same_kind")
        return buffer

    def _run(
        self,
        kernel: str,
        total: int,
        launch: int,
        buffers: Sequence[tuple[int, int]],
        progress: Callable[[int], None] | None,
    ) -> None:
        """Run a kernel over ``total`` threads in launches of at most ``launch`` threads.

        The first launch has a quarter of ``launch``. The size then follows
        :data:`_LAUNCH_SECONDS`.
        """
        floor = min(launch, _MIN_LINES_PER_LAUNCH)
        size = max(floor, launch // 4)
        base = 0
        while base < total:
            threads = min(size, total - base)
            self._parameters["base"] = base
            start = time.perf_counter()
            self._session.launch(kernel, threads, self._parameters.tobytes(), buffers)
            elapsed = time.perf_counter() - start
            base += threads
            if progress is not None:
                progress(base)
            if elapsed > _LAUNCH_SECONDS:
                size = max(floor, size // 2)
            elif elapsed < 0.25 * _LAUNCH_SECONDS:
                size = min(launch, size * 2)

    def squash(self, seeds: np.ndarray, progress: Callable[[int], None] | None = None) -> None:
        """Compute log₁₀ Q⊥ of the field line through each seed (the first pass).

        The result stays on the device as the boundary maps that :meth:`paint` reads.
        :meth:`maps` gives a copy.

        Parameters
        ----------
        seeds
            ``(n, 3)`` Cartesian seed positions in R☉.
        progress
            Called with the number of lines done after each launch.
        """
        self._n_lines = len(seeds)
        self._seeds = self._upload(seeds, np.float32)
        self._maps = self._session.zeros(self._n_lines * 4)
        self._run(
            "boundary_maps",
            self._n_lines,
            _LINES_PER_LAUNCH,
            [(1, self._field), (2, self._seeds), (3, self._maps)],
            progress,
        )

    def maps(self) -> np.ndarray:
        """Return a copy of the result of :meth:`squash`: ``(n,)`` float32 log₁₀ Q⊥, NaN where a
        line has no two clean feet or Q⊥ is not positive and finite."""
        if self._maps is None:
            raise RuntimeError("squash() must run before maps()")
        return self._session.view(self._maps, np.float32, self._n_lines).copy()

    def paint(
        self,
        seeds: np.ndarray | None,
        vg: JitGrid,
        *,
        map_shape: tuple[int, int],
        paint_step: float,
        max_deposits: int,
        closed_dominant: bool,
        progress: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        """Trace each seed to its feet and paint its Q⊥ along its path (the second pass).

        The boundary maps of :meth:`squash` must hold the inner map and then the outer map, each of
        ``map_shape``.

        Parameters
        ----------
        seeds
            ``(n, 3)`` seeds of the lines to paint, or ``None`` to paint the seeds of
            :meth:`squash`.
        vg
            The kernel payload of the volume grid.
        map_shape
            ``(n_theta, n_phi)`` of each boundary map.
        paint_step
            Sample pitch along a line, as a fraction of the local volume cell.
        max_deposits
            The most voxels that one line records.
        closed_dominant
            Polarity of a line with two inner feet. If true: the sign of the foot with the larger
            ``|B·r̂|``. If false: the sign of the sum of the two foot signs, which is zero for feet
            of opposite polarity.
        progress
            Called with the number of lines done after each launch.

        Returns
        -------
        numpy.ndarray
            ``(n, 4)`` uint8 for each line: the :class:`~qorona.trace.Endpoint` code of the
            backward end, the code of the forward end, 1 if its voxel run was full, 1 if the line
            was painted.

        Raises
        ------
        MemoryError
            If the buffers of the build exceed the memory that the device recommends.
        """
        if self._maps is None or self._seeds is None:
            raise RuntimeError("squash() must run before paint()")
        if 2 * map_shape[0] * map_shape[1] != self._n_lines:
            raise ValueError("the boundary maps do not have two maps of map_shape")
        session = self._session
        n_voxels = vg.n_r * vg.n_theta * vg.n_phi
        if n_voxels >= 2**31:
            raise ValueError(
                f"a volume of {n_voxels} voxels is beyond the 32-bit voxel index of the Apple GPU "
                "kernels; lower the resolution factor or build on the CPU (device='cpu')"
            )
        n_lines = self._n_lines if seeds is None else len(seeds)

        # The buffers of the pass: the field, the seeds and maps of squash(), the seeds of this
        # pass if they are other seeds, the line records and the three accumulators. The voxel-run
        # buffer takes the largest launch that keeps the total within the recommended memory.
        fixed = (
            self._field_bytes
            + (12 + 4) * self._n_lines
            + (0 if seeds is None else 12 * n_lines)
            + _LINE_INFO_BYTES * n_lines
            + 3 * 4 * n_voxels
        )
        limit = session.recommended_bytes
        launch = _LINES_PER_LAUNCH
        if limit:
            while launch > _MIN_LINES_PER_LAUNCH and fixed + 4 * launch * max_deposits > limit:
                launch //= 2
            needed = fixed + 4 * launch * max_deposits
            if needed > limit:
                raise MemoryError(
                    f"the volume build needs {needed / 2**30:.1f} GiB of GPU memory and this Mac "
                    f"recommends at most {limit / 2**30:.1f} GiB; lower --resolution-factor or "
                    "--supersample, or build on the CPU with --device cpu"
                )

        block = self._parameters
        block["paint_step"] = paint_step
        block["volume_n_r"] = vg.n_r
        block["volume_n_theta"] = vg.n_theta
        block["volume_n_phi"] = vg.n_phi
        block["volume_spacing"] = vg.spacing_code
        block["volume_r_inner"] = vg.r_inner
        block["volume_r_outer"] = vg.r_outer
        block["volume_exponent"] = vg.exponent
        block["map_n_theta"], block["map_n_phi"] = map_shape
        block["max_deposits"] = max_deposits
        block["closed_dominant"] = int(closed_dominant)

        paint_seeds = self._seeds if seeds is None else self._upload(seeds, np.float32)
        self._n_voxels = n_voxels
        self._sum_q = session.zeros(4 * n_voxels)
        self._count = session.zeros(4 * n_voxels)
        self._sum_pol = session.zeros(4 * n_voxels)
        line_info = session.zeros(n_lines * _LINE_INFO_BYTES)
        runs = session.zeros(4 * launch * max_deposits)
        self._run(
            "paint_lines",
            n_lines,
            launch,
            [
                (1, self._field),
                (2, paint_seeds),
                (3, self._maps),
                (4, self._sum_q),
                (5, self._count),
                (6, self._sum_pol),
                (7, line_info),
                (8, runs),
            ],
            progress,
        )
        result = (
            session.view(line_info, np.uint8, n_lines * _LINE_INFO_BYTES)
            .reshape(n_lines, _LINE_INFO_BYTES)
            .copy()
        )
        for buffer in {runs, line_info, paint_seeds, self._seeds, self._maps, self._field}:
            session.release(buffer)
        self._seeds = self._maps = None
        return result

    def voxel_means(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Reduce the painted sums to the volume (the third pass) and copy it to the host.

        Returns
        -------
        log_q : numpy.ndarray
            ``(n_voxels,)`` float64 log₁₀ of the mean Q⊥ of the lines through each voxel, in the
            flat node order of the volume grid. NaN where no line painted.
        polarity : numpy.ndarray
            ``(n_voxels,)`` float32 sign of the Q⊥-weighted polarity sum, in ``{-1, 0, +1}``.
        covered : float
            The fraction of voxels that at least one line painted.
        """
        if self._sum_q is None or self._count is None or self._sum_pol is None:
            raise RuntimeError("paint() must run before voxel_means()")
        session = self._session
        n_voxels = self._n_voxels
        self._run(
            "voxel_means",
            n_voxels,
            _VOXELS_PER_LAUNCH,
            [(1, self._sum_q), (2, self._count), (3, self._sum_pol)],
            None,
        )
        # Each device buffer is released as soon as its copy exists, to bound the peak memory.
        covered = float(np.count_nonzero(session.view(self._count, np.uint32, n_voxels)) / n_voxels)
        session.release(self._count)
        log_q = session.view(self._sum_q, np.float32, n_voxels).astype(np.float64)
        session.release(self._sum_q)
        polarity = session.view(self._sum_pol, np.float32, n_voxels).copy()
        session.release(self._sum_pol)
        self._sum_q = self._count = self._sum_pol = None
        return log_q, polarity, covered
