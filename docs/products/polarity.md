# Polarity view

The squashing-factor render, coloured by magnetic polarity.

![Polarity-coloured eclipse render of the COCONUT corona](../assets/polarity.png)

```bash
qorona render data/coconut_corona.qor -o data/polarity.png \
    --fov 8 --observer earth --polarity-mode hue
```

| Colour | Field along the line of sight |
|--------|-------------------------------|
| Warm | Outward. |
| Cool | Inward. |
| White | Opposite polarities that cancel, for example at the current sheet between two open-field regions. |

## Flags

| Flag | Command | Use | Default |
|------|---------|-----|---------|
| `--polarity-mode` | `render` | `hue` colours the render by polarity. `none` gives the plain render. | `none` |
| `--closed` | `build` | The polarity of closed loops: `neutral` (white) or `dominant` (the sign of the stronger foot). | `neutral` |

- The volume stores the polarity, so choose `--closed` when you build. An open field line takes the
  sign of B·r̂ at its foot on the photosphere. A closed loop has two feet of opposite sign.
- Camera flags: see [Camera and viewpoint](../camera.md). The other render flags are the same as
  for the [squashing-factor render](squashing-factor.md#flags).

## Exported values

Add `--export fits` to get the values. The FITS file holds two images with the same coordinates:

| Image | Content |
|-------|---------|
| Primary | The line-of-sight average of log₁₀ Q⊥, as for the [squashing-factor render](squashing-factor.md). |
| `POLARITY` | The polarity, float32, from -1 (inward) to +1 (outward). It is the mean footpoint sign along the line of sight, with the same weights as the render. A value near 0 is a closed loop (with the default `--closed neutral`) or opposite polarities that cancel. |

Pixels with no sample are NaN in both images. With the default `--occult eclipse`, so are the
pixels behind the occulter. See [FITS images](../jhelioviewer.md#fits-images) for the coordinates.
