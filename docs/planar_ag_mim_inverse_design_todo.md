# Planar Ag FP-MIM Inverse Design Example

## Goal

Add a new inverse-design example that demonstrates the project can optimize a
two-dimensional metal pattern on a three-dimensional, full-vector FDTD model.
The target device is a Fabry-Perot metal-insulator-metal (FP-MIM) structure:

```text
air
patterned Ag layer          <- inverse-designed x-y pattern, fixed z thickness
fixed SiO2 spacer
fixed Ag back reflector
substrate / outgoing side
```

The light propagation direction is the positive z direction. The design region
is the x-y plane. The x and y directions are periodic, while the upper and
lower z boundaries use CPML.

This is a two-dimensional design-variable problem embedded in a three-dimensional
full-vector simulation. It is not a three-dimensional volumetric topology
optimization.

The immediate objective is to prove that the inverse-design pipeline runs
end-to-end. The example does not need to reproduce the performance reported in
the reference paper.

## Required Decisions

- Preserve the current 2D TMz inverse-design API.
- Add a separate planar 3D inverse-design path.
- Reuse the existing `DesignParameters` filtering and projection machinery where
  possible.
- Reuse the existing differentiable 3D JAX Yee-ADE solver.
- Use exact binary Ag/air material endpoints from the first forward simulation.
- Do not first optimize a continuous material and only binarize afterwards.
- Use initial patterns taken from the supplied reference paper.
- Do not use random seeds, uniform gray densities, or simple rectangles as
  initial structures.
- Do not reproduce the reference paper's generative-model workflow.
- Extract only geometry data, material data, structure dimensions, target
  responses, and suitable objectives from the reference paper.
- Keep the first optimization objective loose: no phase target, continuity
  requirement, minimum-feature constraint, or strict volume constraint is
  required.

## Coordinate Convention

| Axis | Meaning | Boundary |
| --- | --- | --- |
| x | first in-plane transverse direction | periodic |
| y | second in-plane transverse direction | periodic |
| z | positive light propagation and layer-stack direction | CPML at both ends |

The Ag top pattern is stored as a two-dimensional density array:

```text
rho_xy = rho[x, y]
```

That pattern is broadcast into a fixed-thickness Ag layer:

```text
rho_xyz[x, y, z0:z1] = rho_xy[x, y]
```

The FDTD grid remains three-dimensional and full-vector.

## Implementation Checklist

### 1. Inspect and extract reference structures

- [ ] Read `e:\科研资料\逆向设计\示例\oe-34-16-30165.pdf`.
- [ ] Do not adopt the paper's generative-model or diffusion-training method.
- [ ] Extract 2-3 top Ag patterns that can be represented on the available
  x-y design grid.
- [ ] Record the source figure or table for each selected pattern.
- [ ] Record the original period, cell size, Ag/SiO2/Ag layer thicknesses,
  wavelength range, absorption peaks, and reported performance.
- [ ] Convert each selected pattern to an exact `{0, 1}` array.
- [ ] Document any cropping, resampling, or topology-preserving conversion
  needed to fit the chosen design grid.
- [ ] Reject any candidate whose extraction cannot be reproduced from the
  recorded geometry.

### 2. Build the Ag material file

- [ ] Select a reliable Ag optical-constant source for the required wavelength
  range. Prefer Johnson-Christy or another clearly documented dataset that
  covers the chosen example band.
- [ ] Record the source, wavelength range, units, interpolation method, and
  license.
- [ ] Follow the existing Rakić-gold HDF5 schema and material generation script.
- [ ] Fit a passive multipole ADE model using the existing material-fitting
  utilities.
- [ ] Save the fitted material as an HDF5 file, for example:

  ```text
  examples/silver_johnson_christy_1972.h5
  ```

- [ ] Add a reproducible generation script for the HDF5 file.
- [ ] Report fitting error for the real and imaginary parts of the complex
  relative permittivity.
- [ ] Add a material load, schema, endpoint, and accuracy test.

### 3. Add planar 3D design support

- [ ] Add a planar design-region type compatible with a 3D material grid:

  ```text
  PlanarDesignRegion3D
  ```

  It should support:

  - a two-dimensional `DesignParameters.grid_size=(nx, ny)`;
  - a fixed top-layer extent `z0:z1`;
  - an x-y rectangle within the 3D periodic cell;
  - periodic filtering on both design axes.

- [ ] Add a planar inverse-design problem type:

  ```text
  PlanarInverseDesignProblem3D
  ```

- [ ] Implement a function equivalent to `_apply_design`, but for a 3D material
  grid:

  ```text
  apply_design_3d(grid0, rho_xy, region)
  ```

- [ ] Broadcast the binary x-y density through the fixed Ag layer thickness.
- [ ] Support lossless, Drude, and Multipole endpoint materials.
- [ ] Verify that the SiO2 spacer and Ag back reflector are never modified.

### 4. Add binary optimization support

- [ ] Set `binary_material=True` from iteration zero.
- [ ] Ensure every forward FDTD simulation receives only `{0, 1}` material
  densities.
- [ ] Reuse the straight-through estimator behavior used by
  `minimize_binary_ste`.
- [ ] Keep the continuous latent only as an optimizer proposal variable.
- [ ] Use `filter_type=None` in the first implementation so the literature
  pattern is unchanged at iteration zero.
- [ ] Add a 3D binary optimizer entry point or a generic binary optimizer that
  accepts the new problem type.
- [ ] Record the binary pattern actually passed to FDTD at every iteration.
- [ ] Record the fraction of flipped pixels and the latent update size.
- [ ] Raise an error if a forward simulation receives an intermediate material
  density outside `{0, 1}`.

### 5. Define differentiable objectives

- [ ] Reuse the existing Huygens plane source and 3D reflection/transmission
  probe histories.
- [ ] Compute a reference-normalized reflection objective in JAX.
- [ ] Compute a reference-normalized transmission objective in JAX.
- [ ] Compute absorptance as:

  ```text
  A = 1 - R - T
  ```

- [ ] For the first run, use one target frequency and a loose objective, such
  as minimizing reflected power or maximizing absorption.
- [ ] Do not add a phase target in the first run.
- [ ] Do not add continuity or minimum-feature constraints in the first run.
- [ ] Do not add a strict volume constraint in the first run.
- [ ] Keep all quantities used inside the optimizer differentiable and avoid
  calling the NumPy-only post-processing spectrum functions in the loss.
- [ ] Add an optional weighted multi-frequency absorption objective only after
  the single-frequency pipeline is stable.

### 6. Build the FP-MIM forward model

- [ ] Build the material-ID grid for:
  - air;
  - the patterned top Ag layer;
  - the fixed SiO2 spacer;
  - the fixed Ag back reflector.
- [ ] Place the design layer outside both z-CPML regions.
- [ ] Configure the Huygens plane source and reflection/transmission monitors.
- [ ] Verify that y is the in-plane direction and z is the propagation direction
  in all plots and documentation.
- [ ] Run a flat Ag baseline and at least one fixed reference pattern.
- [ ] Check finite fields, finite R/T/A values, and expected near-zero
  transmission through the thick Ag reflector.

### 7. Evaluate literature-derived initial structures

- [ ] Load each extracted binary structure onto the top Ag layer.
- [ ] Run a full forward simulation for each structure.
- [ ] Record:
  - reflectance;
  - transmittance;
  - absorptance;
  - target-frequency response;
  - runtime and device used;
  - topology and metal fill fraction.
- [ ] Choose one or two stable candidates for gradient optimization.
- [ ] Do not add a random, rectangular, or uniform-density fallback.

### 8. Run the inverse-design experiment

- [ ] Initialize the binary optimizer from each selected literature structure.
- [ ] Run a smoke test with a small design grid and limited number of steps.
- [ ] Save the objective history and actual binary-density history.
- [ ] Compare the initial and optimized objectives.
- [ ] Rebuild a fresh exact-binary forward problem from the final pattern.
- [ ] Re-simulate the final pattern independently.
- [ ] Plot:
  - the initial and final binary Ag patterns;
  - objective versus iteration;
  - reflectance/absorptance versus iteration or frequency;
  - x-z and y-z field sections;
  - metal fill fraction and flip history.
- [ ] Save machine-readable results, for example:

  ```text
  inverse_design_planar_ag_mim_3d.npz
  ```

- [ ] Treat a clear reduction in the objective and an independent matching
  forward result as pipeline success. Do not promise paper-level device
  performance.

### 9. Add the notebook

- [ ] Create a new notebook without replacing the existing Rakić-gold notebook.
- [ ] Suggested filename:

  ```text
  inverse_design_planar_ag_mim_3d.ipynb
  ```

- [ ] Organize the notebook as follows:
  1. coordinate convention and FP-MIM geometry;
  2. Ag HDF5 loading and material verification;
  3. 3D source, CPML, monitors, and fixed substrate;
  4. literature-derived binary initial structures;
  5. differentiable absorption/reflection objective;
  6. binary STE optimization;
  7. independent binary forward validation;
  8. objective history, spectra, and field plots;
  9. limitations and reproduction instructions.
- [ ] Add a fast default smoke-test configuration.
- [ ] Document all environment variables or parameters needed for a longer run.
- [ ] Keep saved outputs consistent with the final notebook configuration.

### 10. Tests and documentation

- [ ] Test that fixed spacer/reflector coefficients are unchanged during design
  updates.
- [ ] Test that the x-y density is broadcast only into the requested z-layer.
- [ ] Test that all forward material densities are exactly binary.
- [ ] Test that the 2D design gradient is finite.
- [ ] Compare one or more JAX gradients against finite differences on a small
  problem.
- [ ] Test reference normalization and R+T+A behavior.
- [ ] Update the README and relevant inverse-design documentation.
- [ ] Clearly label the example as a capability smoke test, not a fabricated
  device performance claim.

## Deliverables

- [ ] Reproducible Ag multipole HDF5 file and generation script.
- [ ] Planar 3D design-region and inverse-design API.
- [ ] Binary straight-through optimization support for the planar 3D problem.
- [ ] FP-MIM forward model.
- [ ] Two or three literature-derived binary initial structures and their forward
  results.
- [ ] A completed binary inverse-design run with independent validation.
- [ ] A new notebook.
- [ ] Tests, result NPZ data, plots, and documentation.

## Success Criteria for the First Example

- [ ] The solver runs with positive-z propagation and an x-y design plane.
- [ ] The SiO2 spacer and Ag reflector remain fixed.
- [ ] Every forward simulation uses exact binary Ag/air endpoints.
- [ ] A literature-derived structure can be evaluated without modification to
  its binary topology.
- [ ] The objective and design gradient are finite.
- [ ] The optimizer improves the objective from at least one literature-derived
  starting structure.
- [ ] A fresh exact-binary forward simulation reproduces the reported final
  objective.
- [ ] The notebook runs from top to bottom in a documented smoke-test mode.

## References

### Structure and MIM design

1. A. Dorodnyy, S. M. Koepfli, A. Lochbaum, and J. Leuthold,
   "Design of CMOS-compatible metal-insulator-metal metasurfaces via extended
   equivalent-circuit analysis," *Scientific Reports*, vol. 10, article 17941,
   2020. DOI: [10.1038/s41598-020-74849-5](https://doi.org/10.1038/s41598-020-74849-5).

   Relevant evidence: the MIM stack consists of a reflective metal backplane,
   a transparent dielectric spacer, and a metallic resonator layer. The top
   metal layer supplies the resonant response and the periodic unit-cell
   geometry is optimized.

2. I. Issah, C. Rodriguez Fernandez, M. Habib, S. Chervinskii, and
   H. Caglayan, "Dual-Band Metal-Insulator-Metasurface Absorber,"
   arXiv:2209.00867, 2022.
   [arXiv:2209.00867](https://arxiv.org/abs/2209.00867).

   Relevant evidence: the paper uses an Au-SiO2-Au nanodisc array with a
   100 nm Au back film, 20 nm SiO2 spacer, and 45 nm patterned Au layer.
   The patterned layer is described in an x-z design plane, with x-z and y-z
   field sections. Dual absorption peaks are reported near 647 nm and 1390 nm.

3. T. Qu, J. Zhang, Y. Zhang, J. Wu, and Z. Wu,
   "Physics-constrained active learning diffusion framework for inverse design
   of MIM metasurfaces," *Optics Express*, vol. 34, no. 16, p. 30165, 2026.
   DOI: [10.1364/OE.605206](https://doi.org/10.1364/OE.605206).

   Relevant evidence: direct inverse design of MIM metasurfaces, including
   asymmetric structures, geometric continuity constraints, peak absorption,
   quality factor, and figure of merit. This project should reuse only geometric
   and performance data, not the generative-model method.

4. X. Lu et al., "Classification and Inverse Design of Metasurface Absorber in
   Visible Band," *Advanced Theory and Simulations*, vol. 5, no. 3, article
   2100338, 2022.
   DOI: [10.1002/adts.202100338](https://doi.org/10.1002/adts.202100338).

   Relevant evidence: the inverse-design formulation considers planar geometry
   and layer thickness. This is useful background for distinguishing in-plane
   pattern variables from fixed vertical stack parameters.

### Supplied example paper

- [oe-34-16-30165.pdf](<e:/科研资料/逆向设计/示例/oe-34-16-30165.pdf>).

  This is the primary source for the 2-3 binary initial Ag structures. Extract
  the geometry and dataset values, but do not copy the paper's generative-model
  workflow.

### Interface reference

- Meep, "Adjoint Solver."
  [Official documentation](https://meep.readthedocs.io/en/latest/Python_Tutorials/Adjoint_Solver/).

  Relevant guidance: the adjoint module defines a discrete `MaterialGrid` and a
  `DesignRegion`, computes a differentiable objective through forward and adjoint
  runs, and supports one- and two-dimensional minimum-feature constraints.

## Suggested Execution Order

1. Extract and validate the reference binary patterns.
2. Build and validate the Ag HDF5 material.
3. Implement planar 3D design and binary optimization support.
4. Build the fixed FP-MIM forward model.
5. Evaluate the literature-derived binary structures.
6. Run the single-frequency inverse-design smoke test.
7. Add independent binary validation.
8. Create and execute the notebook.
9. Update tests, documentation, and result artifacts.

## Notes for the Next Conversation

- The project root is `E:\imaginary-fdtdz\fdtdz`.
- The existing 3D JAX solver already uses x/y periodic boundaries, z propagation,
  z-CPML, full-vector fields, differentiable Yee updates, and plane probes.
- The missing part is the inverse-design wrapper and binary optimizer for the
  planar 3D problem, not a new 3D FDTD kernel.
- The first run should prioritize pipeline correctness over device performance.
- The attached PDF is the source for initial patterns and may also provide a
  reference objective.
