# Solution time and frame

COCONUT and MAS files do not record the solution time or the frame of their longitudes, which
sets where longitude 0 points. Provide both with the two flags below. EUHFORIA snapshots carry both
(see [EUHFORIA snapshots](#euhforia-snapshots)), and Icarus snapshots use run settings instead (see
[Icarus snapshots](#icarus-snapshots)).

| Flag | Value | Example |
|------|-------|---------|
| `--timestamp` | The solution time in UTC, using ISO-8601 format. | `2025-10-09T18:19:52` |
| `--frame` | The heliographic frame used for the solution longitudes: `carrington` or `stonyhurst` (`heeq` is also accepted as an alias for `stonyhurst`). | `carrington` |

Pass these flags to every command that reads the solution file: `info`, `build`, `run`, `wl`,
`euv`, `fieldlines`, `export-lines`, `rotate wl` and `rotate euv`.

```bash
qorona build data/coconut_corona.CFmesh.xz -o data/coconut_corona.qor \
    --timestamp 2025-10-09T18:19:52 --frame carrington --outer-radius 8
```

A [`.qor` volume](qperp-volume.md#the-qor-file) stores these values, and every render of the volume
uses them. `render` and `wl` also accept the same flags when reading a volume. They can supply
missing values for a volume built without them, or override the stored values for the current run
only. The original `.qor` file is never modified. The run summary shows the frame being used.

## What needs them

| Feature | Without `--timestamp` | Without `--frame` |
|---------|-----------------------|-------------------|
| Carrington rotation and Julian date in the on-image stamp and the run summary | Left out. | No effect. |
| [`--observer`](camera.md#use-a-real-observer) (also `wl --punch-l3`) | The run stops with an error message. | Carrington is assumed, with a warning. |
| [`--export fits`](jhelioviewer.md#fits-images) | The run stops with an error message. | Carrington is assumed, with a warning. |
| [`fieldlines --export sunjson`, `export-lines`](jhelioviewer.md#field-lines-as-sunjson) | The run stops with an error message. | Carrington is assumed, with a warning. |

- The warning appears only when one of these features is used. The summary then shows
  `carrington frame (assumed)`.
- If you do not know which frame the solution uses, avoid these features. Instead, set the camera
  direction manually with `--longitude` and `--latitude`.

## Carrington or Stonyhurst

| `--frame` | Use it for a run driven by | Longitude 0 |
|-----------|----------------------------|-------------|
| `carrington` | A Carrington synoptic map | Carrington longitude 0 |
| `stonyhurst` (Heliocentric Earth Equatorial, HEEQ) | A magnetogram rotated to the Earth-facing meridian | Faces Earth at every time |

Choosing the wrong frame can turn the solution by up to 180 degrees in longitude. Nothing in the
image or the exported file shows that the frame is wrong.

## Point at Earth by hand

`--observer earth` points the camera at Earth automatically. To obtain the required angles
yourself, use SunPy, which is included with Qorona, to calculate L0 and B0. L0 is the Carrington
longitude of the point facing Earth, and B0 is its heliographic latitude.

```python
from sunpy.coordinates import sun

t = "2025-10-09T18:19:52"  # ISO-8601 UTC string, or compact "20251009181952"
print(sun.L0(t).deg, sun.B0(t).deg)  # L0 = 316.29, B0 = 6.24 (degrees)
```

- In a Carrington frame, use L0 for `--longitude` and B0 for `--latitude`.
- In a Stonyhurst frame, Earth is always at longitude 0. Use B0 for `--latitude`.

## EUHFORIA snapshots

EUHFORIA snapshots use the Stonyhurst (HEEQ) frame, and their file names contain the snapshot
time. Qorona uses both automatically. `--frame` and `--timestamp` override them. See
[EUHFORIA time and frame](euhforia.md#time-and-frame).

## Icarus snapshots

Icarus snapshots use their own reference frame. Instead of `--timestamp` and `--frame`, provide the
run settings of the snapshot (`--par`, or `--magnetogram-time` and `--relaxation`). See
[Icarus run settings](icarus.md#run-settings).
