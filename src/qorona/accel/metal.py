"""Bridge to the Metal framework of macOS: the Apple GPU device, kernel builds, buffers, launches.

The bridge calls the Objective-C runtime and the Metal framework with :mod:`ctypes`. Both are system
libraries of macOS, so the Apple GPU tier needs no package beyond the standard library and NumPy.
The module holds no Qorona numerics: :mod:`qorona.accel.metal_kernels` owns the kernel source, its
parameters and the launches of a volume build.

The import of this module loads no library. :func:`have_metal` loads the frameworks at its first
call, and only on a Mac with Apple silicon, so the import is safe on every platform.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import platform
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

__all__ = ["MetalError", "MetalSession", "device_name", "have_metal"]

_FRAMEWORKS = "/System/Library/Frameworks"

#: ``MTLMathModeSafe``: the compiler keeps IEEE arithmetic, so NaN and infinity keep their meaning.
_MATH_MODE_SAFE = 0
#: ``MTLMathFloatingPointFunctionsFast``: the fast variants of ``log``, ``pow`` and ``atan2``.
_MATH_FUNCTIONS_FAST = 0
#: ``MTLResourceStorageModeShared``: one allocation that the CPU and the GPU both address.
_SHARED_STORAGE = 0


class MetalError(RuntimeError):
    """A Metal call failed: a kernel build, a buffer allocation or a kernel launch."""


class _Size(ctypes.Structure):
    """``MTLSize``: the extent of a compute grid or of a thread group."""

    _fields_ = (
        ("width", ctypes.c_ulong),
        ("height", ctypes.c_ulong),
        ("depth", ctypes.c_ulong),
    )


class _Runtime:
    """The Objective-C runtime and the Metal framework, loaded once for the process."""

    def __init__(self) -> None:
        objc_path = ctypes.util.find_library("objc")
        if objc_path is None:
            raise OSError("the Objective-C runtime library was not found")
        self._objc = ctypes.cdll.LoadLibrary(objc_path)
        ctypes.cdll.LoadLibrary(f"{_FRAMEWORKS}/Foundation.framework/Foundation")
        # Metal gives its default device only to a process that has Core Graphics loaded.
        ctypes.cdll.LoadLibrary(f"{_FRAMEWORKS}/CoreGraphics.framework/CoreGraphics")
        self._metal = ctypes.cdll.LoadLibrary(f"{_FRAMEWORKS}/Metal.framework/Metal")
        self._objc.objc_getClass.restype = ctypes.c_void_p
        self._objc.objc_getClass.argtypes = [ctypes.c_char_p]
        self._objc.sel_registerName.restype = ctypes.c_void_p
        self._objc.sel_registerName.argtypes = [ctypes.c_char_p]
        self._metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        self._metal.MTLCreateSystemDefaultDevice.argtypes = []
        self._senders: dict[tuple[Any, tuple[Any, ...]], Any] = {}
        self._selectors: dict[str, int] = {}

    def selector(self, name: str) -> int:
        """Return the registered selector for a method name."""
        selector = self._selectors.get(name)
        if selector is None:
            selector = self._objc.sel_registerName(name.encode())
            self._selectors[name] = selector
        return selector

    def send(
        self,
        receiver: int | None,
        selector: str,
        *args: Any,
        restype: Any = ctypes.c_void_p,
        argtypes: tuple[Any, ...] = (),
    ) -> Any:
        """Send an Objective-C message. ``argtypes`` are the C types of ``args``.

        Each call goes through a prototype with the exact argument types, because arm64 passes
        the arguments of a variadic call in a different way.
        """
        key = (restype, argtypes)
        sender = self._senders.get(key)
        if sender is None:
            prototype = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)
            sender = prototype(("objc_msgSend", self._objc))
            self._senders[key] = sender
        return sender(receiver, self.selector(selector), *args)

    def new(self, class_name: str) -> int:
        """Return a new instance of a class. The caller owns it."""
        instance = self.send(
            self.send(self._objc.objc_getClass(class_name.encode()), "alloc"), "init"
        )
        if not instance:
            raise MetalError(f"the class {class_name} is not available")
        return int(instance)

    def release(self, instance: int | None) -> None:
        """Give up ownership of an object."""
        if instance:
            self.send(instance, "release", restype=None)

    def responds(self, instance: int, selector: str) -> bool:
        """Whether an object implements a method (a call to a missing method ends the process)."""
        return bool(
            self.send(
                instance,
                "respondsToSelector:",
                self.selector(selector),
                restype=ctypes.c_bool,
                argtypes=(ctypes.c_void_p,),
            )
        )

    def string(self, text: str) -> int:
        """Return an autoreleased ``NSString``. Call it inside :meth:`pool`."""
        value = self.send(
            self._objc.objc_getClass(b"NSString"),
            "stringWithUTF8String:",
            text.encode(),
            argtypes=(ctypes.c_char_p,),
        )
        if not value:
            raise MetalError("the text could not be passed to Metal")
        return int(value)

    def text(self, string: int | None) -> str:
        """Return the text of an ``NSString``, or an empty text for ``nil``."""
        if not string:
            return ""
        raw = self.send(string, "UTF8String", restype=ctypes.c_char_p)
        return raw.decode(errors="replace") if raw else ""

    def describe(self, error: int | None) -> str:
        """Return the description of an ``NSError``."""
        if not error:
            return "no description"
        return self.text(self.send(error, "localizedDescription")) or "no description"

    def create_device(self) -> int:
        """Return the default Metal device. The caller owns it."""
        device = self._metal.MTLCreateSystemDefaultDevice()
        if not device:
            raise MetalError("this Mac has no Metal device")
        return int(device)

    @contextmanager
    def pool(self) -> Iterator[None]:
        """Release the temporary objects that the calls inside the block create."""
        pool = self.new("NSAutoreleasePool")
        try:
            yield
        finally:
            self.send(pool, "drain", restype=None)


@functools.cache
def _runtime() -> _Runtime:
    return _Runtime()


@functools.cache
def device_name() -> str | None:
    """Return the name of the Apple GPU, or ``None`` where the Apple GPU tier cannot run.

    The tier runs on macOS with Apple silicon, in a native (arm64) Python, when Metal has a default
    device. Every failure to reach the device means that the tier is absent.
    """
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    try:
        runtime = _runtime()
        with runtime.pool():
            device = runtime.create_device()
            try:
                return runtime.text(runtime.send(device, "name")) or "Apple GPU"
            finally:
                runtime.release(device)
    except Exception:
        return None


def have_metal() -> bool:
    """Return whether the Apple GPU tier can run on this machine (see :func:`device_name`)."""
    return device_name() is not None


class MetalSession:
    """A Metal device with compiled kernels, a command queue and the buffers of one job.

    Use it as a context manager. The exit releases each buffer and each device object, so a NumPy
    view from :meth:`view` must not be used after it.

    Parameters
    ----------
    source
        Metal Shading Language source.
    kernels
        Names of the kernel functions of ``source`` to compile.
    """

    def __init__(self, source: str, kernels: Sequence[str]) -> None:
        self._rt = _runtime()
        self._buffers: set[int] = set()
        self._pipelines: dict[str, tuple[int, int]] = {}
        self._queue: int | None = None
        self._device: int | None = self._rt.create_device()
        try:
            self._queue = self._rt.send(self._device, "newCommandQueue")
            if not self._queue:
                raise MetalError("the Apple GPU gave no command queue")
            self._compile(source, kernels)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> MetalSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the buffers, the compiled kernels, the command queue and the device."""
        for buffer in self._buffers:
            self._rt.release(buffer)
        self._buffers.clear()
        for state, _ in self._pipelines.values():
            self._rt.release(state)
        self._pipelines.clear()
        self._rt.release(self._queue)
        self._rt.release(self._device)
        self._queue = None
        self._device = None

    def _compile(self, source: str, kernels: Sequence[str]) -> None:
        """Build ``source`` and keep one compute pipeline for each kernel."""
        rt = self._rt
        with rt.pool():
            options = rt.new("MTLCompileOptions")
            try:
                if rt.responds(options, "setMathMode:"):
                    rt.send(
                        options,
                        "setMathMode:",
                        _MATH_MODE_SAFE,
                        restype=None,
                        argtypes=(ctypes.c_long,),
                    )
                    rt.send(
                        options,
                        "setMathFloatingPointFunctions:",
                        _MATH_FUNCTIONS_FAST,
                        restype=None,
                        argtypes=(ctypes.c_long,),
                    )
                else:
                    # A macOS before 15 has one switch for both settings. Without fast math it
                    # keeps IEEE arithmetic and uses the precise math functions.
                    rt.send(
                        options,
                        "setFastMathEnabled:",
                        False,
                        restype=None,
                        argtypes=(ctypes.c_bool,),
                    )
                error = ctypes.c_void_p()
                library = rt.send(
                    self._device,
                    "newLibraryWithSource:options:error:",
                    rt.string(source),
                    options,
                    ctypes.byref(error),
                    argtypes=(ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                )
            finally:
                rt.release(options)
            if not library:
                raise MetalError("the Metal kernels did not build: " + rt.describe(error.value))
            try:
                for name in kernels:
                    self._pipelines[name] = self._pipeline(library, name)
            finally:
                rt.release(library)

    def _pipeline(self, library: int, name: str) -> tuple[int, int]:
        """Return the compute pipeline of one kernel and its thread execution width."""
        rt = self._rt
        function = rt.send(
            library, "newFunctionWithName:", rt.string(name), argtypes=(ctypes.c_void_p,)
        )
        if not function:
            raise MetalError(f"the Metal source has no kernel {name!r}")
        error = ctypes.c_void_p()
        try:
            state = rt.send(
                self._device,
                "newComputePipelineStateWithFunction:error:",
                function,
                ctypes.byref(error),
                argtypes=(ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
            )
        finally:
            rt.release(function)
        if not state:
            raise MetalError(f"the kernel {name!r} did not compile: " + rt.describe(error.value))
        width = rt.send(state, "threadExecutionWidth", restype=ctypes.c_ulong)
        return int(state), max(1, int(width))

    @property
    def recommended_bytes(self) -> int:
        """The device memory that Metal recommends as the most a process holds."""
        return int(
            self._rt.send(self._device, "recommendedMaxWorkingSetSize", restype=ctypes.c_uint64)
        )

    def zeros(self, nbytes: int) -> int:
        """Return a new buffer of ``nbytes`` bytes, which Metal clears to zero.

        Raises
        ------
        MemoryError
            If the device gives no buffer of this size.
        """
        buffer = self._rt.send(
            self._device,
            "newBufferWithLength:options:",
            nbytes,
            _SHARED_STORAGE,
            argtypes=(ctypes.c_ulong, ctypes.c_ulong),
        )
        if not buffer:
            raise MemoryError(f"the Apple GPU gave no buffer of {nbytes / 2**20:.0f} MiB")
        self._buffers.add(buffer)
        return int(buffer)

    def release(self, buffer: int) -> None:
        """Free one buffer before the session ends."""
        self._buffers.discard(buffer)
        self._rt.release(buffer)

    def view(self, buffer: int, dtype: DTypeLike, count: int) -> np.ndarray:
        """Return a NumPy view of the first ``count`` items of a buffer, without a copy.

        The view addresses device memory. It is valid only until the buffer is released.
        """
        pointer = self._rt.send(buffer, "contents")
        raw = (ctypes.c_ubyte * (count * np.dtype(dtype).itemsize)).from_address(pointer)
        return np.frombuffer(memoryview(raw), dtype=dtype, count=count)

    def launch(
        self,
        kernel: str,
        threads: int,
        parameters: bytes,
        buffers: Sequence[tuple[int, int]],
    ) -> None:
        """Run a kernel on ``threads`` GPU threads and wait for its result.

        Parameters
        ----------
        kernel
            Name of a compiled kernel.
        threads
            Number of GPU threads. The kernel reads its index from ``thread_position_in_grid``.
        parameters
            The parameter block, copied to buffer binding 0.
        buffers
            ``(binding, buffer)`` pairs for the other bindings of the kernel.
        """
        rt = self._rt
        state, width = self._pipelines[kernel]
        with rt.pool():
            command = rt.send(self._queue, "commandBuffer")
            encoder = rt.send(command, "computeCommandEncoder")
            if not encoder:
                raise MetalError(f"the Apple GPU did not accept the kernel {kernel!r}")
            rt.send(
                encoder,
                "setComputePipelineState:",
                state,
                restype=None,
                argtypes=(ctypes.c_void_p,),
            )
            rt.send(
                encoder,
                "setBytes:length:atIndex:",
                parameters,
                len(parameters),
                0,
                restype=None,
                argtypes=(ctypes.c_char_p, ctypes.c_ulong, ctypes.c_ulong),
            )
            for binding, buffer in buffers:
                rt.send(
                    encoder,
                    "setBuffer:offset:atIndex:",
                    buffer,
                    0,
                    binding,
                    restype=None,
                    argtypes=(ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong),
                )
            rt.send(
                encoder,
                "dispatchThreads:threadsPerThreadgroup:",
                _Size(threads, 1, 1),
                _Size(width, 1, 1),
                restype=None,
                argtypes=(_Size, _Size),
            )
            rt.send(encoder, "endEncoding", restype=None)
            rt.send(command, "commit", restype=None)
            rt.send(command, "waitUntilCompleted", restype=None)
            error = rt.send(command, "error")
            if error:
                raise MetalError(
                    f"the Apple GPU stopped the kernel {kernel!r}: " + rt.describe(error)
                )
