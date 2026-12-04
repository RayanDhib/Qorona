# Supported models

Qorona identifies the model from the file extension. Use `--model` (`coconut`, `mas`, `euhforia`
or `icarus`) to override the automatic detection.

| Model | Category | Input |
|-------|----------|-------|
| [COCONUT](#coconut) | corona | COOLFluiD `.CFmesh` (also `.xz`-compressed), Tecplot `.plt` |
| [MAS](#mas) | corona | HDF4 or HDF5, one file per variable |
| [EUHFORIA](#euhforia) | heliosphere | VTK `.vts` |
| [Icarus](#icarus) | heliosphere | VTK `.vtu` |

The [solution category](../heliospheric.md#the-solution-category) determines the defaults that
depend on scale. The [References](#references) section lists the papers describing each model.

## COCONUT

COCONUT produces [COOLFluiD](https://github.com/andrealani/COOLFluiD) `.CFmesh` files and Tecplot
`.plt` exports. Qorona reads `.xz`-compressed `.CFmesh` files directly. Pass the solution file to
any command, with its time (see [Solution time and frame](../time-and-frame.md)):

```bash
qorona info data/coconut_corona.CFmesh.xz --timestamp 2025-10-09T18:19:52
```

## MAS

[MAS](https://www.predsci.com/) (Predictive Science) produces one HDF4 or HDF5 file per variable
(for example `rho002.hdf` and `br002.hdf`, or the same names in `.h5`). Pass any file from the set,
and Qorona finds the other variables.

```bash
qorona info br002.hdf
```

- The file name must contain a MAS variable token: `rho`, `br`, `bt`, `bp`, `vr`, `vt`, `vp`, `t`
  or `p`.
- Public MAS solutions are available on [MHDweb](https://www.predsci.com/mhdweb/data_access.php).
- For [EUV imaging](../products/euv.md), keep the temperature (`t`) or pressure (`p`) file
  alongside the other files. If the run's log file, `omas`, is in the same folder, Qorona also reads
  the transition-region temperature from it.
- MAS input requires `pyhdf` (HDF4) or `h5py` (HDF5), both included in the default install. If
  either is missing, the CLI explains how to install it.

## EUHFORIA

EUHFORIA is an MHD model of the inner heliosphere. Qorona reads its VTK `.vts` snapshots:

```bash
qorona info 2015-06-18T01-03-05.vts
```

- Qorona reads the snapshot time from the file name and sets the solution frame to HEEQ
  (Heliocentric Earth Equatorial). This allows `--observer earth` to work without additional flags.
  See [EUHFORIA](../euhforia.md) for the commands and views.
- The domain covers latitudes from -60 to +60 degrees. The polar regions beyond this range are
  [left empty](../euhforia.md#the-latitude-limits).

## Icarus

Icarus is a heliospheric MHD model built on MPI-AMRVAC. Qorona reads its VTK `.vtu` snapshots:

```bash
qorona info data/icarus_snapshot.vtu
```

- Qorona supports single-level grids with uniform or stretched radial spacing. It stops with an
  error if given an adaptively refined (AMR) file.
- Qorona does not support native AMRVAC `.dat` files.
- For the available views and run settings (`--par`, `--magnetogram-time`, `--relaxation`), see
  [Icarus](../icarus.md).

## Adding a model

Adding a new model or file format requires a single reader that implements the common interface.
A contributor guide is planned.

## References

**COCONUT**

- Perri, B., et al. 2022, *The Astrophysical Journal*, 936, 19. The model description, including
  polytropic solutions. [doi:10.3847/1538-4357/ac7237](https://doi.org/10.3847/1538-4357/ac7237)
- Baratashvili, T., et al. 2024, *Astronomy & Astrophysics*, 690, A184. The full MHD model,
  coupled to Icarus from the Sun to Earth.
  [doi:10.1051/0004-6361/202449389](https://doi.org/10.1051/0004-6361/202449389)
- Wang, H., et al. 2025, *Astronomy & Astrophysics*, 694, A234. The time-evolving corona.
  [doi:10.1051/0004-6361/202452279](https://doi.org/10.1051/0004-6361/202452279)

**MAS**

- Mikić, Z., et al. 1999, *Physics of Plasmas*, 6, 2217. The global corona model.
  [doi:10.1063/1.873474](https://doi.org/10.1063/1.873474)
- Linker, J. A., et al. 1999, *Journal of Geophysical Research*, 104, 9809. The corona during Whole
  Sun Month. [doi:10.1029/1998JA900159](https://doi.org/10.1029/1998JA900159)

**EUHFORIA**

- Pomoell, J., & Poedts, S. 2018, *Journal of Space Weather and Space Climate*, 8, A35. The model
  description. [doi:10.1051/swsc/2018020](https://doi.org/10.1051/swsc/2018020)

**Icarus**

- Verbeke, C., et al. 2022, *Astronomy & Astrophysics*, 662, A50. The model description.
  [doi:10.1051/0004-6361/202141981](https://doi.org/10.1051/0004-6361/202141981)
- Baratashvili, T., et al. 2025, *Astronomy & Astrophysics*, 694, A306. Icarus 3.0, the current
  version. [doi:10.1051/0004-6361/202452705](https://doi.org/10.1051/0004-6361/202452705)
