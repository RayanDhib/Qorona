"""Encode a sequence of PNG frames into a movie.

A ``.gif`` is written with Pillow and loops without end. Grey frames (the white-light product) keep
their 256 grey levels exactly. Colour frames share one 256-colour palette, made from frames spread
over the whole movie, with Floyd-Steinberg dither. A GIF stores
the frame delay in steps of 10 ms. Pillow merges two identical consecutive frames into one GIF
frame and adds their delays, so the timing holds while the frame count can drop.

A ``.mp4`` is written with the system program ffmpeg: H.264 in ``yuv420p`` with BT.709 colour
tags, near-lossless (CRF 16). H.264 in ``yuv420p`` needs even frame sizes, so an odd width or
height gets one black column or row. No frame is interpolated or blended.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qorona.config import MOVIE_FORMATS

#: The number of frames, spread over the movie, that set the shared GIF palette.
_PALETTE_SAMPLES = 16

#: The ffmpeg filter of an MP4: pad to even sizes, then convert to BT.709 ``yuv420p``.
_MP4_FILTER = (
    "pad=ceil(iw/2)*2:ceil(ih/2)*2,"
    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
)
#: The ffmpeg output settings of an MP4.
_MP4_OPTIONS = (
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-color_range", "tv", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
    "-profile:v", "high", "-movflags", "+faststart",
)  # fmt: skip


def check_encoder(path: Path) -> None:
    """Raise :class:`RuntimeError` when the program that writes ``path`` is not available.

    An ``.mp4`` needs ffmpeg on ``PATH``; a ``.gif`` needs only Pillow, which the writer checks.
    """
    if path.suffix.lower() == ".mp4" and shutil.which("ffmpeg") is None:
        raise RuntimeError("writing .mp4 needs ffmpeg on PATH; install ffmpeg, or write a .gif")


def write_movie(frames: Sequence[Path], path: Path, fps: float) -> Path:
    """Encode the PNG ``frames``, in order, into the movie ``path`` at ``fps`` frames per second.

    Returns
    -------
    Path
        The movie written.

    Raises
    ------
    ValueError
        If the suffix of ``path`` is not a movie format (:data:`qorona.config.MOVIE_FORMATS`).
    RuntimeError
        If ffmpeg is missing or fails on an ``.mp4``.
    ImportError
        If Pillow is missing for a ``.gif``.
    """
    suffix = path.suffix.lower()
    if suffix == ".gif":
        _write_gif(frames, path, fps)
    elif suffix == ".mp4":
        _write_mp4(frames, path, fps)
    else:
        raise ValueError(f"a movie is one of {MOVIE_FORMATS}, got {path.name!r}")
    return path


def _write_gif(frames: Sequence[Path], path: Path, fps: float) -> None:
    """Write the frames as a looping GIF that shares one palette."""
    try:
        from PIL import Image
    except ImportError as error:
        raise ImportError(
            "writing a .gif needs pillow (part of the default install); install pillow, or "
            "write a .mp4"
        ) from error

    images = []
    for frame in frames:
        with Image.open(frame) as image:
            images.append(image.convert("L") if _is_grey(image) else image.convert("RGB"))
    if all(image.mode == "L" for image in images):
        movie = images
    else:
        rgb = [image.convert("RGB") for image in images]
        palette = _shared_palette(rgb)
        dither = Image.Dither.FLOYDSTEINBERG
        movie = [image.quantize(palette=palette, dither=dither) for image in rgb]
    movie[0].save(
        path, save_all=True, append_images=movie[1:], duration=round(1000.0 / fps), loop=0
    )


def _is_grey(image: Any) -> bool:
    """Return whether ``image`` holds grey levels only (a grey mode, or equal colour channels)."""
    from PIL import ImageChops

    if image.mode in ("L", "LA"):
        return True
    red, green, blue = image.convert("RGB").split()
    return (
        ImageChops.difference(red, green).getbbox() is None
        and ImageChops.difference(green, blue).getbbox() is None
    )


def _shared_palette(images: Sequence[Any]) -> Any:
    """Return a palette image of 256 colours made from frames spread over ``images``."""
    from PIL import Image

    count = min(len(images), _PALETTE_SAMPLES)
    picks = [images[round(i * (len(images) - 1) / max(count - 1, 1))] for i in range(count)]
    width, height = picks[0].size
    montage = Image.new("RGB", (width, height * len(picks)))
    for index, image in enumerate(picks):
        montage.paste(image, (0, index * height))
    return montage.quantize(colors=256, method=Image.Quantize.MEDIANCUT)


def _write_mp4(frames: Sequence[Path], path: Path, fps: float) -> None:
    """Write the frames as an H.264 MP4 through ffmpeg, the PNG frames piped on its input."""
    check_encoder(path)
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None  # check_encoder found it
    command = [
        ffmpeg, "-v", "error", "-y",
        "-f", "image2pipe", "-framerate", f"{fps:g}", "-c:v", "png", "-i", "-",
        "-vf", _MP4_FILTER, *_MP4_OPTIONS, str(path),
    ]  # fmt: skip
    data = b"".join(frame.read_bytes() for frame in frames)
    process = subprocess.run(command, input=data, capture_output=True, check=False)
    if process.returncode != 0:
        message = process.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg could not write {path.name}: {message}")
