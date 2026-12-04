# Movies

Create a movie of an image product as the camera makes one full turn around the Sun. The input is a single snapshot, so only the viewpoint changes. These movies are intended for display; for measurements, use `render`, `wl` or `euv` with `--export`.

| Squashing factor, composite view | EUV, AIA 193 |
|:--------------------------------:|:------------:|
| <video src="../assets/rotation-q.mp4" autoplay loop muted playsinline></video> | <video src="../assets/rotation-euv.mp4" autoplay loop muted playsinline></video> |

```bash
qorona rotate q data/coconut_corona.qor -o data/rotation-q.mp4 --fov 8 --observer earth
qorona rotate euv data/coconut_corona.CFmesh.xz -o data/rotation-euv.mp4 \
    --timestamp 2025-10-09T18:19:52 --frame carrington --range auto --no-colorbar
```

| Command | Product | Input |
|---------|---------|-------|
| `rotate q` | [Squashing-factor render](products/squashing-factor.md), [composite occultation](products/squashing-factor.md#occultation-modes) by default (eclipse for a heliospheric volume) | A `.qor` volume |
| `rotate wl` | [White-light imaging](products/white-light.md) | A solution file or a `.qor` volume |
| `rotate euv` | [EUV imaging](products/euv.md) | A solution file |

Each command reads its input once and accepts the flags of its corresponding product, except for `--export`, `--grayscale` and `--punch-l3`.

```bash
qorona rotate wl data/coconut_corona.qor -o data/rotation-wl.mp4 --observer earth
```

## Flags

| Flag | Use | Default |
|------|-----|---------|
| `-o` | Output movie: `.mp4` or `.gif`. An `.mp4` requires [ffmpeg](https://ffmpeg.org) on your `PATH`. A `.gif` requires no additional program, but is limited to 256 colours and is about 10 times larger. | required |
| `--frames` | Number of frames N in one full turn. Frames are spaced 360/N degrees apart. | 72 |
| `--fps` | Frames per second. | 12 |
| `--keep-frames DIR` | Also save the PNG frames in `DIR`. | none |
| `--width`, `--height` | Frame dimensions, in pixels. | 512 |

- The camera flags define the first frame. For each subsequent frame, the camera longitude decreases by 360/N degrees, in the same direction as the longitude of the sub-Earth point changes as the Sun rotates. See [Camera and viewpoint](camera.md).
- Each frame of `rotate q` or `rotate wl` uses the contrast of a single image at that longitude, so brightness may vary slightly between frames. With `rotate euv --range auto`, the first frame sets the display range for the entire movie.
- Each frame is stamped with its longitude. Use `--no-annotate` to remove the stamp.
- When several EUV channels are selected, one movie is produced for each channel: `NAME_<channel>.mp4`.
