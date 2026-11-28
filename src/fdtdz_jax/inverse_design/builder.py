"""Build inverse-design problems from generic device descriptions."""

import numpy as np

from .planar_problem import PlanarPatternInverseDesignProblem


def build_planar_pattern_problem(
    simulation,
    design_regions,
    objective_arguments,
    objective_functions,
    *,
    constraints=(),
    design_constraints=(),
    reference_probes=None,
    material_ids=None,
    dtype=np.float64,
):
    """Compile a `Simulation3D` into a planar-pattern inverse-design problem.

    The simulation owns the materials, fixed geometry, source, monitor planes
    and CPML configuration.  By default its device material map is used as the
    fixed background for the design layer.  ``material_ids`` may override that
    map when an experiment needs an exact component-aware grid.
    """

    from ..simulation_3d import Simulation3D
    from ..yee_ade_3d import prepare_material_grid_3d, prepare_z_cpml

    if not isinstance(simulation, Simulation3D):
        raise TypeError("simulation must be a Simulation3D.")
    if simulation.source is None:
        raise ValueError("simulation must define a source.")
    if simulation.monitors is None:
        raise ValueError("simulation must define scattering monitors.")
    materials = tuple(simulation.materials.values())
    grid = simulation.grid
    _, device_ids = simulation.material_map()
    if material_ids is not None:
        candidate = np.asarray(material_ids)
        valid_shapes = (grid.shape, (3,) + grid.shape)
        if candidate.shape not in valid_shapes:
            raise ValueError(
                "material_ids must have shape "
                f"{grid.shape} or {(3,) + grid.shape}."
            )
        if not np.issubdtype(candidate.dtype, np.integer):
            raise TypeError("material_ids must contain integers.")
        device_ids = candidate

    boundary = simulation.boundary
    cpml = prepare_z_cpml(
        grid.shape,
        boundary.cpml_width,
        grid.dt,
        grid.dz,
        target_reflection=boundary.target_reflection,
        dtype=dtype,
    )
    material_grid = prepare_material_grid_3d(
        materials,
        device_ids,
        grid.dt,
        grid.dx,
        grid.dy,
        grid.dz,
        dtype=dtype,
        z_cpml=cpml,
        bloch_wavevector=boundary.bloch_wavevector,
    )
    source = simulation.source.build(
        grid,
        dtype=dtype,
        bloch_wavevector=boundary.bloch_wavevector,
        background_eps_r=float(materials[0].eps_r),
    )
    return PlanarPatternInverseDesignProblem(
        material_grid,
        design_regions,
        source,
        reflection_probe_z=simulation.monitors.reflection_z,
        transmission_probe_z=simulation.monitors.transmission_z,
        objective_arguments=objective_arguments,
        objective_functions=objective_functions,
        constraints=constraints,
        design_constraints=design_constraints,
        reference_probes=reference_probes,
    )


__all__ = ["build_planar_pattern_problem"]
