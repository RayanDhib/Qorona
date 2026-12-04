"""Shared image finishing for the rendered products.

The pieces every image-producing path (the Q⊥ render, the white-light / pB products) finishes
with: the per-channel percentile stretch, the dependency-free PNG writer, the two occultation
primitives (the in-integral body mask and the image-level eclipse disk), and the blank pixels of a
domain that does not reach the poles.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from qorona.geometry.camera import Camera

__all__ = [
    "DOMAIN_LIGHT_THRESHOLD",
    "domain_blank",
    "domain_light_fraction",
    "eclipse_alpha",
    "occultation_mask",
    "scale_intensity",
    "write_png",
]

#: A pixel is blank when its line of sight collects less than this fraction of the reference
#: corona's light inside the domain (:func:`domain_light_fraction`).
DOMAIN_LIGHT_THRESHOLD = 0.8
#: Rays per batch in :func:`domain_blank`.
_BLANK_BATCH = 1 << 18


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write a ``(H, W, 3)`` ``uint8`` array to a truecolour 8-bit PNG (no external dependency)."""
    height, width = rgb.shape[:2]

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        crc = struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + body + crc

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit, truecolour RGB
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))  # filter byte 0 per row
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(payload)


def occultation_mask(impact: np.ndarray, s: np.ndarray, r_occult: float) -> np.ndarray:
    """Return ``True`` where a sample is hidden behind the opaque body ``r < r_occult``.

    A sample's scattered light reaches the observer (toward ``+s``) only if its onward path clears
    the body. For a ray that pierces the body (``rho < r_occult``) the body spans
    ``s ∈ [-s_body, +s_body]`` with ``s_body = sqrt(r_occult² - rho²)``, so a sample behind it
    (``s < -s_body``) is occulted; rays that miss the body occult nothing.
    """
    s_body = np.sqrt(np.clip(r_occult**2 - impact[:, None] ** 2, 0.0, None))
    return (impact[:, None] < r_occult) & (s[None, :] < -s_body)


def occulter_impact(impact: np.ndarray, observer_limit: np.ndarray) -> np.ndarray:
    """Return the impact parameter as the occulter sees it.

    A line of sight meets the body only when its closest approach lies in front of the observer
    (``observer_limit > 0``). A perspective ray that looks away from the Sun has its closest
    approach behind the observer, so its occulter impact is infinite. ``observer_limit`` is per ray,
    or one value for every ray.
    """
    return np.where(observer_limit > 0.0, impact, np.inf)


def _cos4_integral(phi: np.ndarray) -> np.ndarray:
    """Return ``∫₀^φ cos⁴ψ dψ``."""
    return 3.0 * phi / 8.0 + np.sin(2.0 * phi) / 4.0 + np.sin(4.0 * phi) / 32.0


def _cos4_weight(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Return ``∫ cos⁴φ dφ`` over ``[low, high]``, and 0 where the interval is empty."""
    return np.where(high > low, _cos4_integral(high) - _cos4_integral(low), 0.0)


def domain_light_fraction(
    origins: np.ndarray,
    directions: np.ndarray,
    impact: np.ndarray,
    observer_limit: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    extent: tuple[float, float] | None,
) -> np.ndarray:
    """Return the fraction of a reference corona's light that each ray collects inside the domain.

    The reference corona has a density proportional to ``r⁻²`` at every latitude and scatters
    sunlight as from a point source. Its pB weight along a ray of impact parameter ``b`` is then
    ``b² / r⁶``, which is ``cos⁴φ dφ`` up to a constant, with ``φ = atan(s / b)``. Along the ray the
    cosine of the colatitude is ``A cos(φ - φ₀)``, with ``A = √((o_z / b)² + d_z²)`` and
    ``φ₀ = atan2(d_z, o_z / b)``. Each polar cap beyond the extent is therefore one interval of
    ``φ``, and the fraction is exact. The path of a ray runs inside the outer sphere, in front of
    the observer, and outside the inner sphere. A ray with no path through the domain gets 1.

    Parameters
    ----------
    origins, directions, impact, observer_limit
        The rays, as :meth:`~qorona.geometry.camera.Rays.packed` gives them: ``origins`` is each
        ray's closest approach to Sun centre, ``directions`` its unit direction toward the observer.
        ``directions`` and ``observer_limit`` may be one row shared by every ray.
    inner_radius, outer_radius
        The radial shell of the domain, in R☉.
    extent
        ``(theta_min, theta_max)`` colatitude edges in radians, with
        ``theta_min < π/2 < theta_max``, or ``None`` for a domain that reaches the poles.

    Returns
    -------
    numpy.ndarray
        ``(m,)`` fraction in ``[0, 1]``.
    """
    fraction = np.ones(impact.shape)
    if extent is None:
        return fraction
    theta_min, theta_max = extent
    if not theta_min < 0.5 * np.pi < theta_max:
        raise ValueError(
            f"the colatitude extent must contain the equator, got {np.degrees(extent)} deg"
        )
    hit = (impact > 0.0) & (impact < outer_radius)
    b = np.where(hit, impact, 1.0)
    outer_half = np.sqrt(np.clip(outer_radius**2 - impact**2, 0.0, None))
    inner_half = np.sqrt(np.clip(inner_radius**2 - impact**2, 0.0, None))
    phi_far = -np.arctan(outer_half / b)
    phi_near = np.arctan(np.minimum(outer_half, observer_limit) / b)
    phi_inner = np.arctan(inner_half / b)
    pieces = ((phi_far, np.minimum(phi_near, -phi_inner)), (phi_inner, phi_near))
    total = sum(_cos4_weight(low, high) for low, high in pieces)

    o_z = origins[:, 2] / b
    d_z = directions[:, 2]
    amplitude = np.hypot(o_z, d_z)
    phase = np.arctan2(d_z, o_z)
    beyond = np.zeros(impact.shape)
    for cosine, centre in ((np.cos(theta_min), phase), (-np.cos(theta_max), phase + np.pi)):
        with np.errstate(divide="ignore", invalid="ignore"):
            half = np.where(amplitude > cosine, np.arccos(cosine / amplitude), 0.0)
        centre = np.mod(centre + np.pi, 2.0 * np.pi) - np.pi
        for low, high in pieces:
            beyond += _cos4_weight(np.maximum(low, centre - half), np.minimum(high, centre + half))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(hit & (total > 0.0), 1.0 - beyond / total, fraction)


def domain_blank(
    camera: Camera, inner_radius: float, outer_radius: float, extent: tuple[float, float] | None
) -> np.ndarray:
    """Return the ``(H·W,)`` mask of the pixels the domain cannot fill.

    A pixel is blank when its line of sight collects less than :data:`DOMAIN_LIGHT_THRESHOLD` of
    the reference corona's light inside the domain (:func:`domain_light_fraction`). The mask
    depends on the view and the domain only. A domain that reaches the poles leaves no pixel
    blank, and the rays are not computed.
    """
    height, width = camera.pixels
    n_rays = height * width
    blank = np.zeros(n_rays, dtype=bool)
    if extent is None:
        return blank
    for start in range(0, n_rays, _BLANK_BATCH):
        stop = min(start + _BLANK_BATCH, n_rays)
        origins, directions, impact, observer_limit = camera.ray_batch(start, stop).packed()
        fraction = domain_light_fraction(
            origins, directions, impact, observer_limit, inner_radius, outer_radius, extent
        )
        blank[start:stop] = fraction < DOMAIN_LIGHT_THRESHOLD
    return blank


def eclipse_alpha(impact: np.ndarray, r_occult: float, softness: float) -> np.ndarray:
    """Return the eclipse occulter's per-ray opacity ``alpha`` in ``[0, 1]``.

    The image-level dark disk, the orthogonal companion to :func:`occultation_mask`, which masks
    individual line-of-sight samples *inside* the integral (the opaque body). This is a
    post-stretch radial darkening on the *finished* image, so it never touches the hot loop and is
    identical across the kernel and NumPy paths. ``alpha = 0`` over the opaque disk core (so it
    reads dark), ramping to ``1`` at the limb, leaving off-limb corona untouched.

    With ``softness <= 0`` the edge is a hard black circle (``alpha = 1`` only where the impact
    parameter is ``>= r_occult``); with ``softness > 0`` ``alpha`` follows a smoothstep across
    ``[r_occult - softness, r_occult]`` for a feathered, slightly-transparent limb. ``impact`` is
    the per-ray impact parameter as the occulter sees it (:func:`occulter_impact`).
    """
    if softness <= 0.0:
        return (impact >= r_occult).astype(np.float64)
    t = np.clip((impact - (r_occult - softness)) / softness, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def scale_intensity(
    values: np.ndarray,
    scaling: Literal["linear", "log"],
    percentiles: tuple[float, float],
    anchor: np.ndarray | None = None,
) -> np.ndarray:
    """Map each channel of a ``(n, C)`` per-pixel array to display intensity in ``[0, 1]``.

    Each channel is stretched between its **own** low/high percentiles: a pooled stretch is
    dominated by the shallow channels and crushes a steep one to ≈0, while per-channel balancing
    lets every channel use the full range. ``NaN`` pixels map to 0.

    ``anchor`` (a boolean mask over the ``n`` pixels) restricts which pixels set the percentiles,
    used to anchor a stretch on the pixels that carry the product (the disk for a low-corona
    preset, the positive-brightness corona for a white-light frame) so background pixels cannot
    drag it. The resulting stretch is still applied to every pixel; the mask falls back to all
    finite pixels where it selects none.
    """
    scaled = np.log10(np.clip(values, 1e-300, None)) if scaling == "log" else values
    out = np.zeros_like(scaled, dtype=np.float64)
    for channel in range(scaled.shape[-1]):
        column = scaled[..., channel]
        finite = np.isfinite(column)
        if not finite.any():
            continue
        sample = finite if anchor is None else finite & anchor
        if not sample.any():
            sample = finite
        low, high = np.percentile(column[sample], percentiles)
        span = high - low if high > low else 1.0
        out[..., channel] = np.nan_to_num(np.clip((column - low) / span, 0.0, 1.0))
    return out
