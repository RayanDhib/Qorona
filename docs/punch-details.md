# PUNCH comparison details

This page covers the details of the [PUNCH comparison](punch.md): instrument frames, observer
position, Level 3 background subtraction and FITS output. PUNCH stands for Polarimeter to Unify the
Corona and Heliosphere, and pB stands for polarized brightness.

## The two frames

PUNCH has three Wide Field Imagers (WFI) and one Narrow Field Imager (NFI). Its Level 3 data come
in two frames, a wide mosaic built from the imagers and the NFI image, and `--instrument` selects
one of them:

| `--instrument` | PUNCH products | Projection | Plate scale | Pixels | Width |
|----------------|----------------|------------|-------------|--------|-------|
| `punch-mosaic` | PAM (polarized mosaic: total brightness and pB), CAM (clear mosaic: total brightness) | ARC | 0.0225 degrees | 4096 x 4096 | 92.16 degrees |
| `punch-nfi` | CNN (clear NFI image: total brightness) | TAN | 30 arcsec | 2048 x 2048 | 17.07 degrees |

- Instrument frames always use the [perspective camera](camera.md#two-cameras).
- Qorona uses the PUNCH reference pixel, so the pixels align one to one with the PUNCH file.
- `--fov-deg`, `--width` and `--height` override the frame dimensions. The frame then no longer
  matches PUNCH.
- The radial range of the solution (`--outer-radius`) must cover the frame. The default coronal
  range ends at 12.5 solar radii, 3.3 degrees from Earth. Qorona warns when the frame extends
  beyond it.
- The NFI example in [Comparing with PUNCH](punch.md#quick-start) sets `--outer-radius` to 25 solar
  radii (6.7 degrees), the outer boundary of that COCONUT solution. The NFI frame extends to 8.5
  degrees, so the example still triggers a warning.
- The NFI frame covers approximately 1.5 to 8.5 degrees from the centre of the Sun (5.6 to 32
  solar radii in the plane of the sky, seen from 1 AU). It is therefore well suited to coronal
  solutions. A heliospheric solution with an inner boundary at 0.1 AU (5.7 degrees) covers only the
  outer part of this frame and misses the inner corona between 1.5 and 5.7 degrees.

## The observer

PUNCH observes from Earth orbit. `--punch-l3` places the camera at Earth's position at the solution
time. Without `--punch-l3`, add `--observer earth` for the same camera position.

- **Coronal solutions** (COCONUT, MAS): provide `--timestamp` and `--frame`. See
  [Solution time and frame](time-and-frame.md).
- **EUHFORIA solutions**: no additional flags are needed. Qorona reads the time from the file name
  and uses the HEEQ frame. See [EUHFORIA time and frame](euhforia.md#time-and-frame).
- **Icarus solutions**: provide the snapshot's run settings instead of `--timestamp` and `--frame`.
  See [Icarus run settings](icarus.md#run-settings).

## The PUNCH Level 3 treatment

PUNCH removes a background from each Level 3 image. For each pixel, it subtracts a value close to
the faintest brightness measured over approximately 32 days (the 2nd percentile). A standard
`qorona wl` image retains the model's full corona, so it cannot be compared directly with Level 3
data.

The `--punch-l3` flag applies the same background subtraction to the model:

1. Qorona renders the model from Earth every 12 hours, covering a period from 16 days before to 16
   days after the solution time.
2. For each pixel, it takes the 2nd percentile across these 65 images as the background.
3. It subtracts this background from the image at the solution time.

Qorona applies this process separately to each of the three polarizer channels, before forming pB.
The solution is a single snapshot, so the background frames differ only through the rotation of
the Sun.

- The PNG uses the PUNCH quicklook display: a gamma 1/2.2 stretch from 0 to the 99th percentile.
  `--punch-l3` cannot be combined with the white-light display flags `--vignette`, `--mgn`,
  `--scaling` or `--percentiles` (see [White-light imaging](products/white-light.md#flags)).
- Processing the mosaic takes about 4 minutes on a laptop.
- Near the inner edge of the model, the background subtraction is unreliable, so Qorona sets the
  pixels within up to 0.36 degrees of that edge (for the mosaic) to zero.
- The images show the K corona of the solution, produced by Thomson scattering from its electrons.
  They do not include the F corona, stray light, point-spread function or instrument vignetting.

## FITS output

The `--export fits` option writes the PUNCH world coordinate system (WCS) header cards, including
the projection, plate scale, reference pixel and observer position. When the frames are expressed
in mean solar brightness (MSB), the raw extensions use the PUNCH unit:
`BUNIT = '2.009e+07 W/(m2 sr)'`.

With `--punch-l3`, the FITS file contains the following extensions:

| Extension | Content |
|-----------|---------|
| `PB`, `TOTAL` | pB and total brightness after background subtraction |
| `PB_FULL`, `TOTAL_FULL` | pB and total brightness without background subtraction (the full K corona) |

The primary header records the background-subtraction settings in the `L3WINDOW`, `L3STEP`,
`L3PCTL`, `L3FRAMES` and `L3BKGPIX` cards.
