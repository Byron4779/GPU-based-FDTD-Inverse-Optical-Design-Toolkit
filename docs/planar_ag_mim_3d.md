# Planar-Pattern Inverse Design

This example is a capability smoke test for a two-dimensional Ag pattern
embedded in a full-vector three-dimensional Yee-ADE simulation. It does not
claim to reproduce the reference paper's device performance.

## Coordinate and stack convention

The design array is `rho[x, y]`, with positive `y` upward in saved patterns.
The x-y design layer is broadcast only through a fixed Ag thickness in z:

```text
air / source side                  low z
patterned Ag, fixed z0:z1           rho_xyz[x,y,z] = rho_xy[x,y]
fixed SiO2 spacer
fixed Ag back reflector
substrate / outgoing side          high z
```

Propagation is positive z. x and y are periodic. z uses CPML at both ends.
The source and monitors follow:

```text
source_z < reflection_probe_z < design_layer < transmission_probe_z
```

The top layer is outside both z-CPML regions. The SiO2 spacer and Ag back
reflector are never part of the design update.

## Literature-derived initial patterns

The source paper is:

T. Qu et al., "Physics-constrained active learning diffusion framework for
inverse design of MIM metasurfaces," *Optics Express* 34(16), 30165 (2026),
[doi:10.1364/OE.605206](https://doi.org/10.1364/OE.605206).

Only geometry and response data are used. The paper's diffusion model and
active-learning workflow are not reproduced.

The paper reports:

| Item | Value |
| --- | ---: |
| x-y period | 3.2 um x 3.2 um |
| Ag resonator thickness | 100 nm |
| SiO2 spacer thickness | 200 nm |
| Ag back-reflector thickness | 100 nm |
| Saved image grid | 40 x 40 |
| Nominal cell pitch | 80 nm |
| Stated wavelength range | 4-12 um |

The paper reports these two dual-peak examples:

| Source | Peak wavelengths | Reported peak absorptance |
| --- | --- | --- |
| Fig. 10 | 5.61 um, 7.8 um | 0.915, 0.844 |
| Fig. 11 | 6.38 um, 9.96 um | 0.933, 0.945 |

These values are reference data only. The capability smoke test makes no claim
to reproduce them.

`examples/extract_planar_ag_mim_patterns.py` extracts these three patterns:

| Name | Source | Metal polarity | 40 x 40 fill |
| --- | --- | --- | ---: |
| `fig8b_bars` | Fig. 8(b) | white | 0.0725 |
| `fig10a_double_peak` | Fig. 10(a) | black | 0.5863 |
| `fig11a_double_peak` | Fig. 11(a) | black | 0.6194 |

Each pattern is sampled at 40 nearest cell centers in each axis and then
reversed vertically so `rho[x, y]` follows positive y upward. There is no
grayscale interpolation. The resulting arrays are stored in
`examples/planar_ag_mim_patterns_40x40.npz` with source page, figure, crop,
cell size, sampling rule, and fill fraction in its `metadata` string.

To regenerate the archive:

```powershell
python examples/extract_planar_ag_mim_patterns.py `
  --pdf "E:\科研资料\逆向设计\示例\oe-34-16-30165.pdf" `
  --output examples/planar_ag_mim_patterns_40x40.npz
```

This optional extraction command requires PyMuPDF. The committed NPZ allows
all simulation and tests to run without the source PDF.

## Silver material

Johnson-Christy silver does not cover the paper's mid-infrared peaks.
The example instead uses Hagemann, Gudat, and Kunz (1975), available as
`Ag/nk/Hagemann` in refractiveindex.info:

- DOI: `10.1364/JOSA.65.000742`
- Database license: CC0 1.0 public-domain dedication
- Source wavelength range: 0.4133-12.4 um
- Fit wavelength range: 2.48-12.4 um
- Solver length unit: 80 nm

The fit uses `fit_passive_material` with one fixed-shape Drude pole and
`eps_inf=1`. Its collision frequency is chosen by a bounded scalar search.
The target-band fit has:

| Error measure | Value |
| --- | ---: |
| Real-part RMS error | about 11.1 |
| Imaginary-part RMS error | about 46.7 |
| Maximum complex absolute error | under 130 |
| Maximum complex relative error | about 4.4% |

These values refer to the analytic fitted permittivity against the tabulated
samples, not to FDTD spectrum accuracy. The machine-readable sidecar
`examples/silver_hagemann_1975_fit.json` contains every fitted sample,
normalization, source, polarity, and test error.

Regenerate the HDF5 and report with:

```powershell
python examples/create_silver_material_hdf5.py
```

## Public planar-pattern API

`fdtdz_jax.inverse_design` now exports:

- `PlanarPatternDesignRegion`
- `apply_planar_pattern`
- `PlanarPatternInverseDesignProblem`
- `minimize_planar_binary_ste`
- `SingleFrequencyReflection`
- `SingleFrequencyTransmissionPower`
- `SingleFrequencyAbsorption`

The concrete MIM stack, Ag material filename, target wavelength and `-A`
objective live in
`examples/planar_ag_mim/model.py`. The core package contains no MIM recipe.

The original 2D TMz `DesignRegion` and `InverseDesignProblem` are unchanged.

The planar problem supports lossless, Drude, and multipole endpoint materials.
It checks that the design layer is outside z-CPML, that source and probe order
follows positive z, and that fixed stack coefficients are outside the update
slice. Every binary STE evaluation records the actual binary material passed
to FDTD, flipped-pixel fraction, material fill fraction, and latent update
size.

At one target frequency, the differentiable JAX objectives are:

```text
R = |DFT(E_device - E_reference)|^2 / |DFT(E_reference)|^2
T = |DFT(E_device)|^2 / |DFT(E_reference)|^2
A = 1 - R - T
```

The ratios use tangential fields on the reflection and transmission monitor
planes, a Hann window, and the empty-cell reference simulation. The NumPy
diffraction workflow is used only for independent post-analysis, not in the
loss.

## Run the smoke test

Install the CUDA JAX backend into the MIM notebook environment without building
the optional native CUDA extension:

**Important:** JAX CUDA wheels are provided for Linux/WSL2, not the native
Windows Anaconda kernel. Seeing the NVIDIA GPU in Windows `nvidia-smi` is not
enough. Use the same CUDA-enabled WSL2 kernel that successfully runs
`complex-permittivity-metasurface-3d`.

Inside WSL2, from the repository checkout:

```bash
export FDTDZ_BUILD_CUDA=0
python -m pip install -e ".[cuda12]"
sudo apt update
sudo apt install fonts-noto-cjk
rm -rf ~/.cache/matplotlib
python examples/planar_ag_mim/check_environment.py
bash examples/planar_ag_mim/run_cuda_wsl.sh
```

The CJK font installation is required for Chinese titles in the Matplotlib
figures. Restart the Jupyter kernel after installing the font or removing the
Matplotlib cache.

On native Windows, keep the CPU runtime and do not attempt to install
`jax[cuda12]`; use the WSL2 GPU kernel for CUDA:

```powershell
$env:FDTDZ_MIM_PLATFORM = "cpu"
```

The MIM example defaults to `FDTDZ_MIM_PLATFORM=cuda`. It raises an error rather
than silently accepting a CPU fallback:

```powershell
$env:PYTHONPATH = "src"
$env:FDTDZ_MIM_PLATFORM = "cuda"
python examples/planar_ag_mim_3d.py
```

To switch the same example to CPU, restart the notebook kernel or start a new
process after setting:

```powershell
$env:FDTDZ_MIM_PLATFORM = "cpu"
```

`FDTDZ_MIM_PLATFORM` accepts `cuda`, `cpu`, or `auto`. The older
`JAX_PLATFORMS` environment variable is also respected when
`FDTDZ_MIM_PLATFORM` is unset. JAX platform selection occurs at import time,
so restarting the kernel is required after a switch.

The default test uses an 8 x 8 design grid obtained by nearest-cell
downsampling from the saved 40 x 40 literature patterns, 800 time steps, a
5.63 um target, two STE evaluations, and exact-binary local flips. It writes:

- `inverse_design_planar_ag_mim_3d.npz`
- `inverse_design_planar_ag_mim_3d.json`
- `inverse_design_planar_ag_mim_3d.png`

The 8 x 8 grid is only for pipeline validation. Use `--design-size 20` or
`--design-size 40` with a longer run for closer resolution. The full 40 grid
uses 80 nm transverse cells and is substantially more expensive on CPU.

Useful arguments:

```text
--design-size 40
--num-steps 2400
--ste-steps 10
--learning-rate 0.1
--flip-iterations 8
--target-wavelength-um 5.63
```

For the refined GPU run:

```powershell
$env:FDTDZ_MIM_PLATFORM = "cuda"
python examples/planar_ag_mim_3d.py `
  --design-size 40 `
  --num-steps 2400 `
  --ste-steps 10 `
  --learning-rate 0.1 `
  --flip-iterations 8
```

## Recorded result

The committed default run selected Fig. 11(a), because its finite
target-frequency absorption was highest among the three evaluated structures.
The flat continuous-Ag baseline gave `R=0.372439`, `T=0.041684`, and
`A=0.585877`; it is a forward diagnostic and not an allowed optimizer seed.
The recorded CPU result is:

| Quantity | Initial | Final, fresh rebuild |
| --- | ---: | ---: |
| Objective `-A` | -0.493198 | -0.556519 |
| R | 0.211441 | 0.223323 |
| T | 0.295361 | 0.220157 |
| A | 0.493198 | 0.556519 |
| Ag fill fraction | 0.6250 | 0.6719 |

The objective decreased by `0.063322`. The independent exact-binary rebuild
reproduced the final objective with zero recorded difference on this CPU run.
All STE and accepted-flip history frames contain only `{0, 1}`. The accepted
flip indices were `[8, 63, 7]`.

The unmodified 40 x 40 Fig. 11(a) pattern was also evaluated directly at the
original resolution. Its 800-step forward produced `R=0.228348`,
`T=0.239247`, and `A=0.532405` with fill fraction `0.619375`. The result is
saved in `inverse_design_planar_ag_mim_40grid_reference.npz`; no topology
downsample is involved in that run.

The field plots omit the source region `z=0..5` and show `z>=6`. Electric-field
magnitude is displayed as `|E|` in `V/m`. The source has no absolute laser-power
calibration, so the empty-cell incident peak at the reflection monitor is used
as a reference amplitude of `1 V/m`; other incident amplitudes scale linearly.
A `gamma=0.35` display mapping keeps fields behind the Ag reflector visible.
The colorbar values remain physical `V/m`, while the intensity-to-color mapping
is intentionally nonlinear.

This improvement belongs to a coarse, short capability test. It is not a
predicted fabrication performance and does not reproduce the absorption peaks
reported by the paper.

## Verification

```powershell
$env:PYTHONPATH = "src"
$env:JAX_PLATFORMS = "cpu"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -m pytest `
  tests/test_planar_inverse_design_3d.py `
  tests/test_planar_silver_material.py `
  tests/test_planar_ag_mim_artifacts.py -q
```

The tests cover:

- x-y density broadcast only in the requested z slab;
- unchanged fixed spacer and reflector coefficients;
- exact `{0,1}` forward material;
- finite planar 3D JAX gradient;
- JAX gradient versus finite difference for a continuous planar design;
- reference-normalized reflection/absorption behavior;
- HDF5 generation, schema round trip, target-band accuracy, and source data;
- deterministic re-extraction of the committed paper patterns;
- binary optimization histories and fresh-forward replay.

## Limitations

- The default 8 x 8 topology is a nearest-cell occupancy downsample; it is not
  equivalent to the paper's 40 x 40 electromagnetic resolution.
- The short source pulse and coarse grid validate the software path, not
  converged optical spectra.
- Only one target frequency is optimized. There is no phase target, continuity
  term, minimum feature size, or strict volume constraint.
- The local flip search can overfit the smoke objective and tends to increase
  metal fill.
- The recorded run used CPU only. GPU timing must be collected separately.
