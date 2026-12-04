# Heliospheric solutions

A heliospheric solution extends from well above the solar surface to 1 astronomical unit (AU) or
beyond. Qorona runs the same pipeline on these solutions, with defaults adapted to their scale.

Each supported heliospheric model has its own page, including a quick start and an overview of its
views:

- [EUHFORIA](euhforia.md): `.vts` snapshots. All commands, including the view from Earth, work
  without additional flags.
- [Icarus](icarus.md): `.vtu` snapshots. The view from Earth and the other features that need the
  time require the [run settings](icarus.md#run-settings) of the snapshot.

## Field lines, Q-maps and other commands

All Qorona commands except `euv` work with heliospheric solutions. `euv` needs a coronal solution,
because a heliospheric solution starts far above the EUV corona. For example, you can create a
[field-line view](products/fieldlines.md) directly from a snapshot, or a [Q-map](products/qmaps.md)
from a volume generated with `build` (see the [EUHFORIA quick start](euhforia.md#quick-start)):

```bash
qorona fieldlines snapshot.vts -o lines.png
qorona qmap       euhforia.qor -o qmap.png
```

## The solution category

Each solution has a **category**: `corona` or `heliosphere`. COCONUT and MAS are coronal models,
while EUHFORIA and Icarus are heliospheric models. The category determines the radial range of the
[Q⊥ volume](qperp-volume.md) (`--inner-radius`, `--outer-radius`) and the render defaults. `info`
displays the category, and each run records it in its [provenance](qperp-volume.md#the-qor-file).

## Defaults that follow the scale

For coronal solutions, scale-dependent parameters have fixed defaults. For heliospheric solutions,
these defaults are derived from the solution's inner and outer boundaries. The last column shows
the values for a sample domain extending from 21.5 to 231.5 solar radii:

| Parameter | Coronal default | Heliospheric default | On the 21.5–231.5 sample |
|-----------|-----------------|----------------------|--------------------------|
| Radial range (`--inner-radius` / `--outer-radius`) | 1.0 / 12.5 | the native radial extent | 21.5 / 231.5 |
| Camera (`--projection`) | orthographic | perspective, observer at 1 AU | perspective |
| Camera field of view | `--fov 12.5` solar radii (10 for `wl`) | `--fov-deg 92.16` degrees, ARC projection | 92.16 degrees |
| Line-of-sight step (`--step`) | 0.02 | 2 × outer radius / 1250 | ~0.37 |
| Render occulter (`--r-occult`, `render`/`run`) | 1.0 | inner radius | 21.5 |
| White-light occulter (`--r-occult`, `wl`) | 1.02 | 1.02 × inner radius | ~21.9 |
| Q-map shell (`--radius`, `qmap`) | 3.0 | 3 × inner radius | 64.5 |
| Camera latitude (`--latitude`) | 0 (solar equatorial plane) | 0 (solar equatorial plane), or Earth's latitude B0 with `--observer earth` | 0 |
| White-light vignette (`--vignette`) | newkirk (COCONUT: adaptive) | newkirk | newkirk |

- Radii, steps and `--fov` values are in solar radii.
- With `--projection orthographic`, a heliospheric solution uses an `--fov` of 2 × the outer radius
  (463 for the sample), a step of `--fov` / 1250, and a latitude of 90 degrees: the top-down view.
- Explicit flags override these defaults for both categories.
- Each run records the values used on the image and in its provenance.

The white-light occulter sits just above the inner boundary and hides the empty region below the
data.

For the white-light [display treatments](products/white-light.md#display-treatments) at
heliospheric distances:

- The default `newkirk` vignette keeps a gentle outward decrease in brightness.
- `--vignette adaptive` increases the contrast of structures.
- `--vignette none` preserves the raw frame with a log stretch.
