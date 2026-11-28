# Core/example separation migration

## Goal

Keep device-independent modeling and inverse-design primitives in
`fdtdz_jax`. Move material-, geometry-, wavelength-, and objective-specific
recipes into `examples`. Do not change numerical physics or reported results.

Implementation status: completed on 2026-11-27, except full GPU execution of
the two complex-permittivity notebooks. Those notebooks were regenerated and
statically validated, but this host has no GPU.

## A. Generic problem builder

- [x] Add `inverse_design/builder.py`.
- [x] Add `build_planar_pattern_problem(...)` based on `Simulation3D`.
- [x] Support an explicit material-ID override for advanced component-aware maps.
- [x] Build CPML, source, material grid, and `PlanarPatternInverseDesignProblem`.
- [x] Test the builder with a synthetic device containing a spacer and reflector.

## B. Remove FP-MIM from the core package

- [x] Move `src/fdtdz_jax/planar_mim.py` into `examples/planar_ag_mim/model.py`.
- [x] Keep MIM geometry, materials, target wavelength and objective in the example.
- [x] Move `resample_binary_pattern` into the example utility layer.
- [x] Replace MIM-specific scattering post-processing with a neutral function.
- [x] Remove MIM symbols and lazy imports from `fdtdz_jax.__init__`.
- [x] Remove import-time `jax_enable_x64` mutation from library code.
- [x] Update scripts, notebook builders, tests, MANIFEST and documentation.

## C. Generalize the 2D gold-air example

- [x] Move `sparse_random_design` into `examples/inverse_design_2d_gold`.
- [x] Move `phase_180_constraints` into the gold example.
- [x] Move example-only thickness, area and aspect-ratio constraints into the
  gold example.
- [x] Rename metal volume constraints to material-neutral volume constraints.
- [x] Rename validation fields from metal/air to material/background.
- [x] Require an explicit target phase in general phase metrics.
- [x] Replace metal-specific continuation metadata with a generic mapping.
- [x] Update the gold notebook, builders, docs and tests.

## D. Refactor the 3D complex-permittivity example

- [x] Keep the generic `Simulation3D`, geometry, material and unit APIs.
- [x] Add `examples/complex_permittivity_3d/model.py`.
- [x] Share the gold model, layer stack, cylinder, source and monitors between
  the ordinary and HDF5 notebooks.
- [x] Route planar inverse-design examples through the generic builder.
- [x] Move shared geometry helpers out of private imports between modules.

## E. Neutral terminology

- [x] Keep core APIs free of gold, silver, Ag and MIM names.
- [x] Update metasurface-specific module/function names where the implementation
  is actually a general periodic source or scattering workflow.
- [x] Preserve compatibility aliases only for genuinely general APIs.
- [x] Do not add compatibility shims for example-only functions.

## F. Verification

- [x] The generic builder has no example-data dependency.
- [x] Gold-air smoke tests pass.
- [x] FP-MIM smoke test result and replay remain unchanged.
- [ ] Both complex-permittivity 3D notebooks remain executable.
  - Generated and statically checked; full execution requires a CUDA kernel.
- [x] No notebook imports a device model from the core package.
- [x] Run non-slow tests, notebook execution and distribution checks.
- [x] Update README and documentation with the three-layer architecture.
