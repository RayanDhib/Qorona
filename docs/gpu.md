# GPU acceleration

`build` and `render` use an NVIDIA GPU when numba finds one (a driver and the CUDA toolkit). You do
not need other packages or settings. On a Mac, `build` can use the Apple GPU: see
[Apple silicon](#apple-silicon).

```bash
qorona build ... --device gpu                       # use the GPU (error if none is usable)
qorona build ... --device cpu                       # use the CPU kernels (the reference)
qorona build ... --device gpu --precision float64   # all double precision (~2x slower than mixed)
qorona render ... --device cpu                      # render on the CPU
```

| Flag | Values | Default |
|------|--------|---------|
| `--device` | `auto` uses an NVIDIA GPU when one is usable, and the CPU otherwise. `gpu` stops with an error if no GPU is usable. `cpu` uses the CPU kernels and never touches the GPU. | `auto` |
| `--precision` | GPU only. `mixed`: float32 for the field interpolation (`build`) or the volume samples (`render`), float64 for all else. `float64`: all double precision. `float32` (`build` only): experimental, all single precision. | `mixed` |

- The CPU kernels are the reference. The GPU gives the same images.
- Qorona tests the GPU with a small kernel before it reads the solution. If the GPU is there but
  cannot run the kernels, `auto` prints one warning with the cause and runs on the CPU. `gpu` stops
  at once and gives the cause. Two known causes are a missing CUDA toolkit and a toolkit that is
  newer than the driver supports.
- `mixed` and `float64` give images that look the same on the log scale.
  [`validation/render_parity.py`](https://github.com/RayanDhib/Qorona/blob/main/validation/render_parity.py)
  measures the agreement of the render.
- The GPU memory use adapts to the free memory, so the same command runs on small cards and at high
  resolution.
- The volume provenance and the run summary record the backend and the precision.

Volume build times (RTX 4080 or 32-core CPU, mixed precision; examples only, not a benchmark):

| Q⊥ volume                                                |    GPU |     CPU |
|----------------------------------------------------------|-------:|--------:|
| `--quality standard` (default), 384x360x720 (100 M vox)  |  ~85 s |  ~9 min |
| `--quality high`, 576x540x1080 (336 M vox)               | ~3 min | ~22 min |

Render times on the high-quality volume (same hardware, line-of-sight integration only):

| Render (1024x1024)                   |   GPU |    CPU |
|--------------------------------------|------:|-------:|
| default (`--step 0.02`)              |  ~2 s |   ~9 s |
| near-limb fine step (`--step 0.002`) |  ~9 s |  ~78 s |

Use these times to set the `--time` of a [SLURM job](getting-started/hpc.md).

## Apple silicon

On a Mac with Apple silicon, `--device gpu` builds the Q⊥ volume on the Apple GPU. It uses Metal,
which comes with macOS, so there is nothing to install.

```bash
qorona build data/coconut_corona.CFmesh.xz -o data/coconut_corona.qor \
    --timestamp 2025-10-09T18:19:52 --frame carrington --outer-radius 8 --device gpu
```

Build times for the [quick start](getting-started/first-eclipse-image.md) solution on an M4 Max
(16 cores, 64 GB; examples only, not a benchmark):

| Q⊥ volume                                                | Apple GPU |     CPU | Speedup |
|----------------------------------------------------------|----------:|--------:|--------:|
| `--quality fast`, 192x180x360 (12 M vox)                 |     1.5 s |  ~2 min |    ~80x |
| `--quality standard` (default), 384x360x720 (100 M vox)  |     4.3 s |  ~8 min |   ~110x |
| `--quality high`, 576x540x1080 (336 M vox)               |     9.5 s | ~19 min |   ~120x |

These are the times of the build stage, which the run summary shows as `build`. Reading and
resampling the solution and writing the `.qor` file stay on the CPU, so the whole command takes
about 27 s, 40 s and 72 s. On the CPU it takes 2.5, 8.5 and 20 minutes.

- `--device auto` stays on the CPU on a Mac. Ask for the GPU with `--device gpu`.
- The Apple GPU computes in single precision. It does not accept `--precision float64`; use
  `--device cpu` for a double-precision volume.
- Only the volume build runs on the Apple GPU, with the default `paint` builder. `render` and
  `rotate q` run on the CPU and stop with an error if you give them `--device gpu`. `qorona run
  --device gpu` builds on the GPU and renders on the CPU.
- The Apple GPU shares the memory of the Mac. The high preset needs about 15 GB. If a volume does
  not fit, the build stops and names the flags that make it smaller.

The single-precision volume is close to the CPU volume, but it is not identical. In the example at
the standard preset, 0.3 % of the voxels differ by more than 0.01 in log₁₀ Q⊥ and 0.05 % by more
than 0.1. The renders look the same: in the quick start image, 20 of a million pixels differ by
more than 8 of the 255 levels.
[`validation/metal_parity.py`](https://github.com/RayanDhib/Qorona/blob/main/validation/metal_parity.py)
measures the agreement on analytic fields.
