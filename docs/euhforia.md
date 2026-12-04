# EUHFORIA

[EUHFORIA](getting-started/supported-models.md#euhforia) is an MHD model of the inner
heliosphere. Qorona reads its VTK `.vts` snapshots. All commands on this page work without
additional flags.

## Quick start

Replace `snapshot.vts` with your snapshot file. Qorona reads the snapshot time from its name (see
[Time and frame](#time-and-frame)).

```bash
qorona info   snapshot.vts
qorona build  snapshot.vts -o euhforia.qor
qorona render euhforia.qor -o qperp_1au.png
qorona wl     snapshot.vts -o wl.png
```

`info` displays the snapshot time, read from the file name, and the frame, `stonyhurst` (HEEQ).
`build` computes the [Q⊥ volume](qperp-volume.md) once, and `render` generates images from it.
`wl` renders a [white-light](products/white-light.md) image directly from the snapshot.

## Views

The default view is from 1 AU, in the solar equatorial plane and at HEEQ longitude 0, the direction
of Earth. It uses the [perspective camera](camera.md#two-cameras), with a field of view of 92.16
degrees, matching the width of a [PUNCH](punch.md) mosaic:

```bash
qorona wl snapshot.vts -o wl_1au.png
```

To view the snapshot from Earth at the snapshot time, add `--observer earth`. The camera then moves
to the distance and the heliographic latitude (B0) of Earth at that time:

```bash
qorona wl snapshot.vts -o wl_earth.png --observer earth
```

The top-down view looks down from solar north, with the equatorial plane filling the frame. The
heliospheric current sheet and streamer belt appear face-on, as spiral arms. On a heliospheric
solution, `--projection orthographic` alone gives this view: it moves the camera to latitude 90
degrees and widens the field of view to the whole domain.

| Q⊥ | White light |
|----|-------------|
| ![Top-down Q⊥ view of an EUHFORIA snapshot](assets/euhforia-top-qperp.png) | ![Top-down white-light view of an EUHFORIA snapshot](assets/euhforia-top-wl.png) |

```bash
qorona render euhforia.qor -o hcs_qperp.png --projection orthographic
qorona wl     snapshot.vts -o hcs_wl.png --projection orthographic
```

To set the width of the default view, use `--fov-deg` (degrees). `--fov` (solar radii) works only
with `--projection orthographic`.

## Compare with PUNCH

To compare a snapshot with a PUNCH Level 3 file from the same time, add `--instrument` and
`--punch-l3`. `--punch-l3` applies the PUNCH Level 3 background subtraction to the model, with the
observer at Earth at the snapshot time, so no additional observer flags are needed. `--export fits`
writes the file that the comparison script reads:

```bash
qorona wl snapshot.vts -o euhforia_l3.png --instrument punch-mosaic --punch-l3 --export fits
```

See [Comparing with PUNCH](punch.md) for the comparison script.

## Time and frame

EUHFORIA snapshots use the HEEQ (Heliocentric Earth Equatorial) frame, so Earth is always at
longitude 0. Qorona reads the snapshot time from the file name, which contains it in the format
`YYYY-MM-DDTHH-MM-SS`.

- `--timestamp` and `--frame` override the time from the file name and the HEEQ frame. See
  [Solution time and frame](time-and-frame.md).
- If the file has been renamed and no longer contains the timestamp, provide `--timestamp` for
  features that require the time, such as `--observer earth` and `--punch-l3`.

## The latitude limits

The EUHFORIA domain covers latitudes from -60 to +60 degrees. Qorona leaves the regions beyond
these limits empty: they contain no plasma, field lines or Q⊥. The [Q-map](products/qmaps.md)
displays these regions as missing data.

A line of sight passing through these empty regions misses part of its light. For each pixel,
Qorona computes how much of the light of a smooth reference corona along the line of sight falls
inside the domain. Below 80%, the pixel stays black. This applies to white-light images and PUNCH
Level 3 frames, and also to Q⊥ renders, whose lines of sight cross the same empty regions.

From 1 AU near the equatorial plane, as in the default view and the Earth view, this blanks the
sectors above and below the Sun. The top-down view keeps the full image, because its light comes
from near the equatorial plane.

## Defaults

Scale-dependent defaults are derived from the snapshot's inner and outer boundaries. See
[Defaults that follow the scale](heliospheric.md#defaults-that-follow-the-scale).
