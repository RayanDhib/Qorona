# Icarus

[Icarus](getting-started/supported-models.md#icarus) is a heliospheric MHD model built on
MPI-AMRVAC. Qorona reads its VTK `.vtu` snapshots. The quick-start commands work without additional
flags. The Earth view and the PUNCH comparison require the [run settings](#run-settings): the
magnetogram time and the relaxation of the run.

## Quick start

Replace `snapshot.vtu` with your snapshot file.

```bash
qorona info   snapshot.vtu
qorona build  snapshot.vtu -o icarus.qor
qorona render icarus.qor -o qperp_1au.png
qorona wl     snapshot.vtu -o wl.png
```

`build` computes the [Q⊥ volume](qperp-volume.md) once, and `render` generates images from it.
`wl` renders a [white-light](products/white-light.md) image directly from the snapshot. To use
`--observer earth` with `render` later, also provide the [run settings](#run-settings) to `build`.

## Views

The default view is from 1 AU, in the solar equatorial plane and at longitude 0 of the Icarus
frame, which rotates with the Sun. It uses the [perspective camera](camera.md#two-cameras), with a
field of view of 92.16 degrees, matching the width of a [PUNCH](punch.md) mosaic:

```bash
qorona wl snapshot.vtu -o wl_1au.png
```

To view the snapshot from Earth at the snapshot time, add `--observer earth` and the
[run settings](#run-settings). Replace the values below with those of your run:

```bash
qorona wl snapshot.vtu -o wl_earth.png --observer earth \
    --magnetogram-time 2025-09-10T00:04:00 --relaxation 0
```

The top-down view looks down from solar north, with the equatorial plane filling the frame. The
heliospheric current sheet and streamer belt appear face-on, as spiral arms. On a heliospheric
solution, `--projection orthographic` alone gives this view: it moves the camera to latitude 90
degrees and widens the field of view to the whole domain.

```bash
qorona render icarus.qor -o hcs_qperp.png --projection orthographic
```

To set the width of the default view, use `--fov-deg` (degrees). `--fov` (solar radii) works only
with `--projection orthographic`.

## Compare with PUNCH

See [Comparing with PUNCH](punch.md#quick-start) for an example comparing an Icarus snapshot with a
PUNCH polarized mosaic.

## Run settings

An Icarus snapshot uses the Icarus frame, which rotates with the Sun and has a sidereal period of
24.47 days. The `TIME` field of the `.vtu` file counts hours from the start of the run. The run
settings convert it to UTC and give the position of Earth in the Icarus frame at the snapshot time.

Provide the run settings instead of `--timestamp` and `--frame`, as in the [Earth view](#views)
above. They are required for `--observer`, `wl --punch-l3`, `--export fits`,
`fieldlines --export sunjson` and `export-lines` (see [Export to JHelioviewer](jhelioviewer.md)).

| Flag | Value |
|------|-------|
| `--par` | The run's `.par` file. Qorona reads `magnetogram_time`, `relaxation`, `cme_insertion` and `delta_phi` from it. |
| `--magnetogram-time` | The UTC time of the run's magnetogram. Without `--par`, `cme_insertion` and `delta_phi` default to 0. If your run sets either, use `--par`. |
| `--relaxation` | The number of days of relaxation before the magnetogram time. Use 0 if the run starts at the magnetogram time. Without `--par`, it has no default: give it with `--magnetogram-time`. |

- If you have the `.par` file, use `--par`. Values supplied with `--magnetogram-time` and
  `--relaxation` override those read from the file.
- For a `.qor` volume, provide the run settings to `build`. `render` reads them from the volume.
- The summary printed at the end of the run displays the snapshot time. Check that it matches the
  time you expect.

## Defaults

Scale-dependent defaults are derived from the snapshot's inner and outer boundaries. See
[Defaults that follow the scale](heliospheric.md#defaults-that-follow-the-scale).
