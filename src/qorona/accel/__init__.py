"""Optional acceleration surface: the numba probe, the device selection and the kernel payloads.

The hot path (the per-line DOPRI5 transport that builds the Q⊥ volume) is accelerated by a
scalar-per-lane nopython kernel in :mod:`qorona.accel.kernels`, run one field line per thread under
``prange``. numba ships in the default install but a lean install may omit it: when it is absent
the tracer falls back to the validated NumPy integrator, so importing this package never fails.
The dispatcher in :mod:`qorona.trace.integrator` asks :data:`HAVE_NUMBA` once and only imports
the kernel module (which does ``import numba``) when it is available.

Two GPU tiers sit above the CPU kernels. The CUDA tier (:mod:`qorona.accel.cuda_kernels`) runs the
tracer, the volume builders and the render on an NVIDIA GPU. The Apple GPU tier
(:mod:`qorona.accel.metal_kernels`) runs the paint builder of the volume on a Mac with Apple
silicon, in float32. :func:`resolve_device` selects the tier of a stage, and only it checks whether
a GPU can run its kernels.

Each fact about a tier has one home in this module: its place in the selection
(:func:`resolve_device`), the stages that it has kernels for (:func:`has_kernel`), its precision
(:func:`tier_precision`) and the name of its device (:func:`gpu_name`). A further tier is a further
member of :data:`Tier`, its check, and its branch in each of these functions. Outside this module
it needs its kernels, and one branch in the dispatcher of each stage that it serves. The
dispatchers are the tracer (:mod:`qorona.trace.integrator`), the volume builders
(:mod:`qorona.squashing.volume`) and the render (:mod:`qorona.render.los`). If a dispatcher gets a
tier that it has no branch for, it stops with an error.

A JIT-capable :class:`~qorona.field.base.Field` opts in by implementing ``_jit_field()`` returning a
:class:`JitField`, the raw payload the transport kernel needs, since the ``Field`` ABC, the
grid/spacing dataclasses, and the RHS closures do not survive nopython. The painting kernel
additionally bins points into a *volume* grid described by :class:`JitGrid`, returned by
:meth:`~qorona.resample.grid.SphericalGrid._jit_grid`.
"""

from __future__ import annotations

import functools
import warnings
from typing import Literal, NamedTuple, assert_never

import numpy as np

try:
    import numba as _numba  # noqa: F401

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only in no-numba installs
    HAVE_NUMBA = False

#: A stage that :func:`resolve_device` selects a tier for. ``"trace"`` is the tracer, the squashing
#: factor, the boundary maps and the ``per-voxel`` and ``reference`` builders of the volume.
#: ``"paint"`` is the ``paint`` builder of the volume. ``"render"`` is the render of Q⊥.
Stage = Literal["trace", "paint", "render"]

#: A hardware tier: ``"cuda"`` (an NVIDIA GPU), ``"metal"`` (the Apple GPU) or ``"cpu"``.
Tier = Literal["cuda", "metal", "cpu"]

#: The stages that have a kernel on the Apple GPU. The CUDA tier has a kernel for each stage.
_METAL_STAGES: frozenset[Stage] = frozenset({"paint"})


def apply_workers(workers: int | None) -> None:
    """Set the numba thread count for the accelerated kernels: the shared thread-control helper.

    ``None`` leaves numba at its current count (all cores by default); ``1`` is serial; any value is
    clamped to numba's configured ceiling. A no-op without numba (every NumPy fallback is
    single-threaded). ``set_num_threads`` is process-global, so a stage that leaves ``workers`` at
    ``None`` inherits the count an earlier stage set.
    """
    if not HAVE_NUMBA or workers is None:
        return
    import numba

    numba.set_num_threads(max(1, min(workers, numba.config.NUMBA_NUM_THREADS)))


class JitField(NamedTuple):
    """The raw, nopython-friendly payload a field hands to the kernel.

    One flat record covers both supported field kinds; the fields irrelevant to a kind carry
    harmless placeholders (a ``(1, 1, 1, 3)`` array for the dipole's ``b_padded``; zeros for the
    grid's dipole scalars), so the kernel sees a single, consistently-typed argument.

    Attributes
    ----------
    kind
        ``0`` = gridded :class:`~qorona.field.sampled.SampledField`; ``1`` = analytic dipole.
    b_padded
        Gridded: the ghost-padded ``(n_r+2G, n_theta+2G, n_phi+2G, 3)`` Cartesian B array the
        tricubic reads. Dipole: an unused placeholder.
    n_r, n_theta, n_phi
        Unpadded grid node counts (gridded only).
    spacing_code
        Radial spacing law: ``0`` logarithmic, ``1`` power-law, ``2`` uniform (gridded only).
    r_inner, r_outer
        Domain bounding radii (the spacing endpoints for the grid; ``R_⊙``/``R_S`` for the dipole),
        used for both the radial index map and the boundary-crossing classification.
    exponent
        Power-law spacing exponent (gridded power-law only; ``1.0`` otherwise).
    moment, background
        Dipole moment ``m`` and background field ``B₀`` (dipole only).
    char_const
        The dipole's constant CFL cell metric ``_CHARACTERISTIC_FRACTION·(R_S - R_⊙)`` (dipole
        only; the grid computes its metric per point).
    cos_theta_min, cos_theta_max
        Cosines of the colatitude edges of the domain, for the latitude boundary test
        ``z > r·cos_theta_min or z < r·cos_theta_max``. A domain that reaches the poles carries
        :data:`~qorona.geometry.WHOLE_SPHERE_COSINES`, which the test never reaches.
    """

    kind: int
    b_padded: np.ndarray
    n_r: int
    n_theta: int
    n_phi: int
    spacing_code: int
    r_inner: float
    r_outer: float
    exponent: float
    moment: float
    background: float
    char_const: float
    cos_theta_min: float
    cos_theta_max: float


class JitGrid(NamedTuple):
    """The raw spherical-grid geometry the paint kernel forward-bins swept-path points into.

    Just the index map a :class:`~qorona.resample.grid.SphericalGrid` realizes (node counts, the
    radial spacing law and its endpoints, the power-law exponent), handed to the kernel since the
    grid/spacing dataclasses do not survive nopython. The volume grid the painter fills is distinct
    from (and usually finer than) the field grid the lines are traced on, so it is passed alongside
    the field's :class:`JitField` rather than read from it.

    Attributes
    ----------
    n_r, n_theta, n_phi
        Unpadded grid node counts.
    spacing_code
        Radial spacing law: ``0`` logarithmic, ``1`` power-law, ``2`` uniform.
    r_inner, r_outer
        Radial spacing endpoints (the inner/outer node radii), for the radial index map.
    exponent
        Power-law spacing exponent (``1.0`` for the other laws).
    cos_theta_min, cos_theta_max
        Cosines of the colatitude edges of the domain the grid holds data for (see
        :class:`JitField`); :data:`~qorona.geometry.WHOLE_SPHERE_COSINES` when it reaches the poles.
    """

    n_r: int
    n_theta: int
    n_phi: int
    spacing_code: int
    r_inner: float
    r_outer: float
    exponent: float
    cos_theta_min: float
    cos_theta_max: float


class GpuMemoryBudget(NamedTuple):
    """Per-build device-memory grants for the paint path, probed from free VRAM.

    Attributes
    ----------
    accumulator_bytes
        Budget for one tile of the f64 ``sum_q``/``count``/``sum_pol`` accumulators; the tile
        planner grows the tile count until a tile fits it.
    voxel_buffer_bytes
        Budget for the per-chunk ``(chunk, max_deposits)`` int32 swept-voxel buffer; the paint
        chunk size is derived from it.
    """

    accumulator_bytes: int
    voxel_buffer_bytes: int


#: Fractions of *free* VRAM granted to the paint accumulators and the per-chunk voxel buffer; the
#: remainder covers kernel scratch, the seed/value uploads, and the display reserve. Probed per
#: build (after the one-shot field upload), so any GPU size works without hard-coded byte counts.
_ACCUMULATOR_VRAM_FRACTION = 0.6
_VOXEL_BUFFER_VRAM_FRACTION = 0.15


def gpu_memory_budget() -> GpuMemoryBudget:
    """Probe free VRAM and return the paint path's device-memory grants.

    Call after staging the long-lived uploads (the padded field), so the probe reflects what the
    accumulators and chunk buffers may actually use.
    """
    from numba import cuda

    free_bytes, _ = cuda.current_context().get_memory_info()
    return GpuMemoryBudget(
        accumulator_bytes=max(1, int(free_bytes * _ACCUMULATOR_VRAM_FRACTION)),
        voxel_buffer_bytes=max(1, int(free_bytes * _VOXEL_BUFFER_VRAM_FRACTION)),
    )


class _BackendStatus(NamedTuple):
    """The result of the check of one GPU backend on this machine.

    Attributes
    ----------
    usable
        Whether the backend can run its kernels.
    fault
        The cause when a device is present and cannot run the kernels. ``None`` when the backend
        is usable, and when the machine has no device for it.
    """

    usable: bool
    fault: str | None = None


_ABSENT = _BackendStatus(usable=False)
_USABLE = _BackendStatus(usable=True)

#: The fault of an NVIDIA device that numba cannot compile kernels for.
_NO_CUDA_TOOLKIT = "numba did not find the CUDA toolkit"

#: The CUDA error of a kernel that the driver cannot link, and the reading that follows the cause.
_PTX_VERSION_ERROR = "CUDA_ERROR_UNSUPPORTED_PTX_VERSION"
_PTX_VERSION_HINT = "the CUDA toolkit is probably newer than the GPU driver supports"

#: The longest cause that a message quotes, in characters.
_CAUSE_LIMIT = 300


def _cause(error: BaseException) -> str:
    """Return the class and the message of an exception on one line, cut at the cause limit."""
    message = "; ".join(" ".join(line.split()) for line in str(error).splitlines() if line.strip())
    cause = f"{type(error).__name__}: {message}" if message else type(error).__name__
    if len(cause) > _CAUSE_LIMIT:
        cause = cause[:_CAUSE_LIMIT].rstrip() + " ..."
    return f"{cause}; {_PTX_VERSION_HINT}" if _PTX_VERSION_ERROR in cause else cause


def _launch_cuda_probe() -> None:
    """Compile, link and launch a one-thread CUDA kernel, and check the value that it returns."""
    from numba import cuda
    from numba.core.errors import NumbaPerformanceWarning

    @cuda.jit
    def probe(out: np.ndarray) -> None:
        out[0] = 1.0

    with warnings.catch_warnings():
        # A launch of one thread always warns about low occupancy.
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
        out = cuda.to_device(np.zeros(1))
        probe[1, 1](out)
        value = float(out.copy_to_host()[0])
    if value != 1.0:
        raise RuntimeError(f"the test kernel returned {value!r}, not 1.0")


@functools.cache
def _cuda_status() -> _BackendStatus:
    """Check once whether the CUDA tier can run kernels on this machine.

    The tier is absent without numba, without a driver, or without a device. A device has a fault
    when numba cannot compile for it, or when a first kernel fails to compile, link, run or return
    its value. The check catches every exception, so a GPU that cannot run never stops a run that
    the CPU can do.
    """
    if not HAVE_NUMBA:
        return _ABSENT
    try:
        from numba import cuda

        if not cuda.is_available():
            # numba also reports no GPU when the CUDA toolkit is missing. Only that case leaves a
            # device that the driver lists.
            return _BackendStatus(False, _NO_CUDA_TOOLKIT) if len(cuda.gpus) > 0 else _ABSENT
    except Exception:
        return _ABSENT
    try:
        _launch_cuda_probe()
    except Exception as error:
        status = _BackendStatus(False, _cause(error))
        try:
            # The probe made a context on the device. A run on the CPU must not keep its memory.
            cuda.close()
        except Exception:
            pass
        return status
    return _USABLE


@functools.cache
def _metal_status() -> _BackendStatus:
    """Check once whether the Apple GPU tier can run its kernels on this machine.

    The tier is absent where :func:`qorona.accel.metal.have_metal` is false. A device is present
    with a fault when the kernels do not build on it.
    """
    from qorona.accel.metal import have_metal

    if not have_metal():
        return _ABSENT
    try:
        from qorona.accel.metal_kernels import check_kernels

        check_kernels()
    except Exception as error:
        return _BackendStatus(False, _cause(error))
    return _USABLE


@functools.cache
def _warn_cpu_fallback(cause: str) -> None:
    """Print, once for the process, that the NVIDIA GPU cannot run the kernels and the CPU runs."""
    from rich.markup import escape

    from qorona.console import print_warning

    print_warning(
        f"the NVIDIA GPU cannot run the kernels ({escape(cause)}); running on the CPU. "
        "Use device='cpu' to skip the GPU check"
    )


def has_kernel(tier: Tier, stage: Stage) -> bool:
    """Return whether a tier has a kernel for a stage."""
    if tier == "cuda" or tier == "cpu":
        return True
    if tier == "metal":
        return stage in _METAL_STAGES
    assert_never(tier)


def resolve_device(requested: str, stage: Stage, *, no_kernel: str | None = None) -> Tier:
    """Resolve a requested device mode to the hardware tier that runs a stage.

    ``"cpu"`` always selects the CPU and checks no GPU. ``"auto"`` selects the CUDA tier when an
    NVIDIA GPU can run the kernels, and the CPU otherwise. ``"gpu"`` demands a GPU: the CUDA tier,
    or the Apple GPU tier for a stage that has a kernel there. ``"auto"`` never selects the Apple
    GPU.

    A GPU is checked at the first request that can select it, and the result is kept for the
    process. Each stage and the provenance stamp therefore get the same answer. A GPU that is
    present and cannot run its kernels gives the CPU under ``"auto"``, with one warning that names
    the cause. Under ``"gpu"`` it gives an error.

    Parameters
    ----------
    requested
        One of ``"auto"``, ``"gpu"``, ``"cpu"``.
    stage
        The stage that runs on the tier.
    no_kernel
        The reason why no kernel can run the work of the caller, or ``None`` when one can.
        Examples are a field or a grid without a kernel payload, and a stored path. With a reason
        no GPU is checked: ``"auto"`` gives the CPU, and ``"gpu"`` raises with the reason.

    Returns
    -------
    Tier
        ``"cuda"``, ``"metal"`` or ``"cpu"``.

    Raises
    ------
    ValueError
        If ``requested`` is not a known mode, or ``"gpu"`` is requested and no GPU of this machine
        can run the work.
    """
    if requested not in ("auto", "gpu", "cpu"):
        raise ValueError(f"device must be one of ('auto', 'gpu', 'cpu'), got {requested!r}")
    if requested == "cpu":
        return "cpu"
    if no_kernel is not None:
        if requested == "gpu":
            raise ValueError(f"device='gpu' cannot be used because {no_kernel}; use device='auto'")
        return "cpu"
    return _resolve_gpu(requested, stage)


def _resolve_gpu(requested: str, stage: Stage) -> Tier:
    """Select the tier of a stage for a request that can use a GPU (``"auto"`` or ``"gpu"``).

    The only caller of the GPU checks. The CUDA tier comes first.
    """
    cuda_status = _cuda_status()
    if cuda_status.usable:
        return "cuda"
    if requested == "auto":
        if cuda_status.fault is not None:
            _warn_cpu_fallback(cuda_status.fault)
        return "cpu"
    if cuda_status.fault is not None:
        raise ValueError(
            "device='gpu' requested, but the NVIDIA GPU cannot run the kernels "
            f"({cuda_status.fault}); use device='cpu'"
        )
    from qorona.accel.metal import have_metal

    if not have_metal():
        raise ValueError(
            "device='gpu' requested, but this machine has no GPU that Qorona can use; "
            "use device='auto' or device='cpu'"
        )
    if not has_kernel("metal", stage):
        raise ValueError(
            "device='gpu' requested, but the Apple GPU runs only the paint builder of the Q⊥ "
            "volume and this stage has no Apple GPU kernel; use device='auto' or device='cpu'"
        )
    metal_status = _metal_status()
    if not metal_status.usable:
        raise ValueError(
            "device='gpu' requested, but the Apple GPU cannot run the kernels "
            f"({metal_status.fault}); use device='cpu'"
        )
    return "metal"


def tier_precision(tier: Tier, requested: str) -> str:
    """Return the precision mode that applies on a tier for a requested precision mode.

    The Apple GPU tier has one precision, float32, because Metal has no double precision.
    ``"mixed"`` and ``"float32"`` both give it. The CUDA and CPU tiers give the requested mode.

    Raises
    ------
    ValueError
        If the tier is the Apple GPU and ``requested`` is ``"float64"``.
    """
    if tier == "metal":
        if requested == "float64":
            raise ValueError(
                "precision='float64' is not available on the Apple GPU, which computes in float32; "
                "use device='cpu' for a float64 build"
            )
        return "float32"
    if tier == "cuda" or tier == "cpu":
        return requested
    assert_never(tier)


def gpu_name(tier: Tier) -> str | None:
    """Return the name of the GPU of a tier (for the provenance stamp), or ``None`` for the CPU."""
    if tier == "cuda":
        from numba import cuda

        name = cuda.get_current_device().name
        return name.decode() if isinstance(name, bytes) else str(name)
    if tier == "metal":
        from qorona.accel.metal import device_name

        return device_name()
    if tier == "cpu":
        return None
    assert_never(tier)


__all__ = [
    "HAVE_NUMBA",
    "GpuMemoryBudget",
    "JitField",
    "JitGrid",
    "Stage",
    "Tier",
    "apply_workers",
    "gpu_memory_budget",
    "gpu_name",
    "has_kernel",
    "resolve_device",
    "tier_precision",
]
