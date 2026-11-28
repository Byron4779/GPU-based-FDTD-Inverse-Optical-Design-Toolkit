"""Planar-pattern inverse design for the three-dimensional Yee-ADE solver.

The design variables are a two-dimensional density on an x-y plane.  The
density is broadcast through a fixed-thickness slab along positive-z
propagation; it is not a three-dimensional volumetric topology variable.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

import jax
import jax.numpy as jnp

from ..jax_yee_ade_3d import JAXMaterialGrid3D
from ..jax_yee_ade_3d import jax_material_grid_3d
from ..jax_yee_ade_3d import jax_yee_ade_3d_state
from ..jax_yee_ade_3d import simulate_jax_yee_ade_3d_plane_probes
from ..jax_yee_ade_3d import (
    simulate_jax_yee_ade_3d_plane_probes_with_snapshots,
)
from ..sources_3d import HuygensPlaneSource3D
from ..yee_ade_3d import MaterialGrid3D
from ..yee_ade_3d import initialize_yee_ade_3d
from .constraints import DesignConstraint
from .constraints import ScalarConstraint
from .materials_jax import as_eps
from .materials_jax import eps_inf_of
from .materials_jax import interpolate_coefficients
from .materials_jax import interpolate_multipole
from .materials_jax import material_coefficients
from .materials_jax import pole_coefficients
from .materials_jax import pole_count
from .optimize import minimize_binary_ste
from .parameterization import DesignParameters
from .parameterization import filtered_projected


class PlanarDesignSpec3D(NamedTuple):
    """Hashable planar design-region snapshot used inside ``jax.jit``."""

    x0: int
    x1: int
    y0: int
    y1: int
    z0: int
    z1: int
    grid_size: Tuple[int, int]
    filter_type: Optional[str]
    radius: float
    sigma: float
    periodic_axes: Optional[Tuple[int, ...]]
    binary_material: bool
    dx: float
    dy: float
    beta: float
    eta: float
    dispersive: bool
    multipole: bool
    medium1: float
    medium2: float
    background_coeff: Tuple[float, float, float, float, float]
    design_coeff: Tuple[float, float, float, float, float]
    background_eps_inf: float
    design_eps_inf: float
    background_pole: Tuple[Tuple[float, float, float, float, float], ...]
    design_pole: Tuple[Tuple[float, float, float, float, float], ...]
    p: float
    damping: float


def _integral(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    return int(value)


@dataclass(frozen=True)
class PlanarPatternDesignRegion:
    """An x-y density broadcast through a fixed z-extent in a 3D grid."""

    design_parameters: DesignParameters
    x0: int
    x1: int
    y0: int
    y1: int
    z0: int
    z1: int

    def __post_init__(self):
        for name in ("x0", "x1", "y0", "y1", "z0", "z1"):
            _integral(name, getattr(self, name))
        nx = self.x1 - self.x0
        ny = self.y1 - self.y0
        nz = self.z1 - self.z0
        if nx <= 0 or ny <= 0 or nz <= 0:
            raise ValueError("planar design region extents must be positive.")
        if (nx, ny) != tuple(self.design_parameters.grid_size):
            raise ValueError(
                f"design-region x-y slice ({nx}, {ny}) does not match "
                f"grid_size {self.design_parameters.grid_size}."
            )
        if self.design_parameters.damping:
            raise ValueError(
                "the 3D Yee-ADE solver does not support design damping."
            )

    @property
    def shape(self):
        return (
            self.x1 - self.x0,
            self.y1 - self.y0,
            self.z1 - self.z0,
        )

    def spec(self, dt, dtype=np.float64, maximum_poles=0) -> PlanarDesignSpec3D:
        dp = self.design_parameters
        if dp.is_multipole:
            background = (0.0, 0.0, 0.0, 0.0, 0.0)
            design = (0.0, 0.0, 0.0, 0.0, 0.0)
            medium1 = 0.0
            medium2 = 0.0
            background_eps_inf = eps_inf_of(dp.medium1)
            design_eps_inf = eps_inf_of(dp.medium2)
            background_pole = tuple(
                tuple(row)
                for row in pole_coefficients(
                    dp.medium1, dt, maximum_poles, dtype
                )
            )
            design_pole = tuple(
                tuple(row)
                for row in pole_coefficients(
                    dp.medium2, dt, maximum_poles, dtype
                )
            )
        elif dp.is_dispersive:
            background = tuple(material_coefficients(dp.medium1, dt, dtype))
            design = tuple(material_coefficients(dp.medium2, dt, dtype))
            medium1 = 0.0
            medium2 = 0.0
            background_eps_inf = 0.0
            design_eps_inf = 0.0
            background_pole = ()
            design_pole = ()
        else:
            background = (0.0, 0.0, 0.0, 0.0, 0.0)
            design = (0.0, 0.0, 0.0, 0.0, 0.0)
            medium1 = as_eps(dp.medium1)
            medium2 = as_eps(dp.medium2)
            background_eps_inf = 0.0
            design_eps_inf = 0.0
            background_pole = ()
            design_pole = ()
        return PlanarDesignSpec3D(
            x0=self.x0,
            x1=self.x1,
            y0=self.y0,
            y1=self.y1,
            z0=self.z0,
            z1=self.z1,
            grid_size=tuple(dp.grid_size),
            filter_type=dp.filter_type,
            radius=dp.radius,
            sigma=dp.sigma,
            periodic_axes=dp.periodic_axes,
            binary_material=dp.binary_material,
            dx=dp.dx,
            dy=dp.dy,
            beta=dp.beta,
            eta=dp.eta,
            dispersive=dp.is_dispersive,
            multipole=dp.is_multipole,
            medium1=medium1,
            medium2=medium2,
            background_coeff=background,
            design_coeff=design,
            background_eps_inf=background_eps_inf,
            design_eps_inf=design_eps_inf,
            background_pole=background_pole,
            design_pole=design_pole,
            p=dp.p,
            damping=dp.damping,
        )


def _projected_planar_density(rho_xy, spec):
    return filtered_projected(
        rho_xy,
        spec.grid_size,
        spec.filter_type,
        spec.radius,
        spec.sigma,
        spec.dx,
        spec.dy,
        spec.beta,
        spec.eta,
        spec.periodic_axes,
        spec.binary_material,
    )


def apply_planar_pattern(grid0, rho_xy, region):
    """Overlay an x-y density only into ``region.z0:region.z1``.

    ``grid0`` is a :class:`JAXMaterialGrid3D`.  The returned grid changes only
    the requested x-y rectangle and z slab. The two-dimensional density is
    broadcast along z before endpoint-material ADE coefficients are formed.
    """

    if not isinstance(grid0, JAXMaterialGrid3D):
        raise TypeError("grid0 must be a JAXMaterialGrid3D.")
    if not isinstance(region, PlanarPatternDesignRegion):
        raise TypeError("region must be a PlanarPatternDesignRegion.")
    maximum_poles = int(grid0.pole_coefficients.shape[-2])
    spec = region.spec(
        float(np.asarray(grid0.dt)),
        grid0.coefficients.dtype,
        maximum_poles,
    )
    density = _projected_planar_density(rho_xy, spec)
    return _apply_projected_design_3d(grid0, density, spec)


def _apply_projected_design_3d(grid0, density, spec):
    """Apply a filtered density with a precomputed static design spec."""

    density = jnp.broadcast_to(
        density[:, :, None],
        (spec.x1 - spec.x0, spec.y1 - spec.y0, spec.z1 - spec.z0),
    )

    coefficients = grid0.coefficients
    multipole_mask = grid0.multipole_mask
    multipole_eps_inf = grid0.multipole_eps_inf
    pole_grid = grid0.pole_coefficients
    x_slice = slice(spec.x0, spec.x1)
    y_slice = slice(spec.y0, spec.y1)
    z_slice = slice(spec.z0, spec.z1)
    component_z_region = (slice(None), x_slice, y_slice, z_slice)
    interpolation_p = 1.0 if spec.binary_material else spec.p

    if spec.multipole:
        eps_inf, pole = interpolate_multipole(
            spec.background_eps_inf,
            spec.design_eps_inf,
            spec.background_pole,
            spec.design_pole,
            density,
            p=interpolation_p,
        )
        a0 = 1.0 / eps_inf
        updated_coefficients = jnp.zeros_like(coefficients[component_z_region])
        updated_coefficients = updated_coefficients.at[..., 0].set(a0)
        coefficients = coefficients.at[component_z_region].set(
            updated_coefficients
        )
        multipole_eps_inf = multipole_eps_inf.at[component_z_region].set(
            eps_inf
        )
        pole_grid = pole_grid.at[component_z_region].set(pole)
        multipole_mask = multipole_mask.at[component_z_region].set(True)
    elif spec.dispersive:
        background = jnp.asarray(
            spec.background_coeff, dtype=coefficients.dtype
        )
        design = jnp.asarray(spec.design_coeff, dtype=coefficients.dtype)
        coefficient = interpolate_coefficients(
            background, design, density, p=interpolation_p
        )
        coefficients = coefficients.at[component_z_region].set(coefficient)
    else:
        eps = (
            spec.medium1
            + density**interpolation_p * (spec.medium2 - spec.medium1)
        )
        updated_coefficients = jnp.zeros_like(coefficients[component_z_region])
        updated_coefficients = updated_coefficients.at[..., 0].set(1.0 / eps)
        coefficients = coefficients.at[component_z_region].set(
            updated_coefficients
        )

    return grid0._replace(
        coefficients=coefficients,
        multipole_mask=multipole_mask,
        multipole_eps_inf=multipole_eps_inf,
        pole_coefficients=pole_grid,
    )


def _as_probe_pair(probes, name):
    if not isinstance(probes, (tuple, list)) or len(probes) != 2:
        raise ValueError(f"{name} must contain reflection and transmission.")
    result = tuple(np.asarray(value) for value in probes)
    if result[0].shape != result[1].shape:
        raise ValueError(f"{name} probe histories must have matching shapes.")
    if result[0].ndim != 4 or result[0].shape[1] != 2:
        raise ValueError(
            f"{name} probes must have shape (time, 2, nx, ny)."
        )
    return result


class PlanarPatternInverseDesignProblem:
    """Binary-capable inverse-design problem for a planar 3D x-y pattern."""

    def __init__(
        self,
        grid,
        design_regions,
        source,
        reflection_probe_z,
        transmission_probe_z,
        objective_arguments,
        objective_functions,
        constraints=(),
        design_constraints=(),
        reference_probes=None,
    ):
        if not isinstance(grid, MaterialGrid3D):
            raise TypeError("grid must be a MaterialGrid3D.")
        if not isinstance(source, HuygensPlaneSource3D):
            raise TypeError("source must be a HuygensPlaneSource3D.")
        if source.direction != 1:
            raise ValueError("planar-pattern inverse design requires +z propagation.")
        if tuple(source.shape) != tuple(grid.shape):
            raise ValueError("source shape must match the material-grid shape.")
        self.grid = grid
        self.source = source
        self.reflection_probe_z = _integral(
            "reflection_probe_z", reflection_probe_z
        )
        self.transmission_probe_z = _integral(
            "transmission_probe_z", transmission_probe_z
        )
        self.design_regions = (
            list(design_regions)
            if isinstance(design_regions, (list, tuple))
            else [design_regions]
        )
        if not self.design_regions:
            raise ValueError("at least one planar design region is required.")
        for region in self.design_regions:
            if not isinstance(region, PlanarPatternDesignRegion):
                raise TypeError(
                    "design_regions must contain PlanarPatternDesignRegion "
                    "objects."
                )
        self.num_design_params = [
            region.design_parameters.num_params
            for region in self.design_regions
        ]
        self.num_design_regions = len(self.design_regions)
        self.objective_arguments = list(objective_arguments)
        self.objective_functions = (
            list(objective_functions)
            if isinstance(objective_functions, (list, tuple))
            else [objective_functions]
        )
        self.constraints = (
            [constraints]
            if isinstance(constraints, ScalarConstraint)
            else list(constraints)
        )
        for constraint in self.constraints:
            if not isinstance(constraint, ScalarConstraint):
                raise TypeError(
                    "constraints must contain ScalarConstraint instances."
                )
        self.design_constraints = (
            [design_constraints]
            if isinstance(design_constraints, DesignConstraint)
            else list(design_constraints)
        )
        for constraint in self.design_constraints:
            if not isinstance(constraint, DesignConstraint):
                raise TypeError(
                    "design_constraints must contain DesignConstraint objects."
                )
        self._validate_regions()
        dtype = grid.coefficients.dtype
        self._grid0 = jax_material_grid_3d(grid, dtype=dtype)
        self._state0 = jax_yee_ade_3d_state(
            initialize_yee_ade_3d(grid), grid, dtype=dtype
        )
        if reference_probes is None:
            reference_probes = self._solve_reference_probes()
        reference_probes = _as_probe_pair(reference_probes, "reference_probes")
        self.reference_probes = tuple(
            jnp.asarray(value, dtype=dtype) for value in reference_probes
        )
        self.f_bank: List[float] = []
        self._rebuild()

    def _validate_regions(self):
        nx, ny, nz = self.grid.shape
        if self.grid.z_cpml is None:
            raise ValueError("planar-pattern inverse design requires z-CPML.")
        cpml_width = int(self.grid.z_cpml.width)
        indices = (
            self.source.electric_z_index,
            self.source.magnetic_z_index,
            self.reflection_probe_z,
            self.transmission_probe_z,
        )
        if any(index < cpml_width or index >= nz - cpml_width for index in indices):
            raise ValueError("source and probes must lie outside z-CPML.")
        if not (
            self.source.electric_z_index
            < self.reflection_probe_z
            < self.transmission_probe_z
        ):
            raise ValueError(
                "for +z propagation require source_z < reflection_z < "
                "transmission_z."
            )
        for region in self.design_regions:
            if not (
                0 <= region.x0 < region.x1 <= nx
                and 0 <= region.y0 < region.y1 <= ny
                and 0 <= region.z0 < region.z1 <= nz
            ):
                raise ValueError(
                    f"planar design region {region} lies outside grid "
                    f"shape {(nx, ny, nz)}."
                )
            if region.z0 < cpml_width or region.z1 > nz - cpml_width:
                raise ValueError(
                    "design layer must lie outside both z-CPML regions."
                )
            if not (
                self.reflection_probe_z
                < region.z0
                < region.z1
                < self.transmission_probe_z
            ):
                raise ValueError(
                    "reflection probe, design layer, and transmission probe "
                    "must follow positive-z order."
                )
            if region.design_parameters.is_multipole:
                required = max(
                    pole_count(region.design_parameters.medium1),
                    pole_count(region.design_parameters.medium2),
                )
                if required > self.grid.maximum_poles:
                    raise ValueError(
                        "design-region material needs more poles than the grid "
                        "was built with."
                    )

    def _solve_reference_probes(self):
        _, probes = simulate_jax_yee_ade_3d_plane_probes(
            self._grid0,
            self._state0,
            self.source.electric_waveform,
            self.source.magnetic_waveform,
            self.source.transverse_profile,
            np.asarray(self.source.polarization_xy, dtype=np.float32),
            electric_source_z=self.source.electric_z_index,
            magnetic_source_z=self.source.magnetic_z_index,
            reflection_probe_z=self.reflection_probe_z,
            transmission_probe_z=self.transmission_probe_z,
        )
        return probes

    def _rebuild(self):
        self._specs = tuple(
            region.spec(
                self.grid.dt,
                self.grid.coefficients.dtype,
                self.grid.maximum_poles,
            )
            for region in self.design_regions
        )
        self._quantities_fn = self._build_quantities()
        self._loss_fn = self._build_loss()
        self._value_and_grad = jax.jit(jax.value_and_grad(self._loss_fn))
        self._constrained_evaluator = self._build_constrained_evaluator()

    def _projected_densities(self, rho):
        rho = jnp.asarray(rho)
        densities = []
        offset = 0
        for spec in self._specs:
            n = int(np.prod(spec.grid_size))
            densities.append(
                _projected_planar_density(rho[offset : offset + n], spec)
            )
            offset += n
        return tuple(densities)

    def _apply(self, rho):
        rho = jnp.asarray(rho, dtype=self._grid0.coefficients.dtype)
        grid = self._grid0
        offset = 0
        for spec in self._specs:
            n = int(np.prod(spec.grid_size))
            density = _projected_planar_density(
                rho[offset : offset + n], spec
            )
            grid = _apply_projected_design_3d(grid, density, spec)
            offset += n
        return grid

    def _build_quantities(self):
        def quantities(rho):
            grid = self._apply(rho)
            _, probes = simulate_jax_yee_ade_3d_plane_probes(
                grid,
                self._state0,
                self.source.electric_waveform,
                self.source.magnetic_waveform,
                self.source.transverse_profile,
                np.asarray(self.source.polarization_xy, dtype=np.float32),
                electric_source_z=self.source.electric_z_index,
                magnetic_source_z=self.source.magnetic_z_index,
                reflection_probe_z=self.reflection_probe_z,
                transmission_probe_z=self.transmission_probe_z,
            )
            outputs = {
                "reflection": probes[0],
                "transmission": probes[1],
                "reference_reflection": self.reference_probes[0],
                "reference_transmission": self.reference_probes[1],
            }
            return tuple(quantity(outputs) for quantity in self.objective_arguments)

        return quantities

    def _objective_from_quantities(self, quantities):
        values = [
            function(*quantities) for function in self.objective_functions
        ]
        return jnp.sum(jnp.stack([jnp.asarray(value) for value in values]))

    def _build_loss(self):
        quantities_fn = self._quantities_fn

        def loss(rho):
            return self._objective_from_quantities(quantities_fn(rho))

        return loss

    def _constraint_values(self, quantities, kind):
        values = []
        for constraint in self.constraints:
            if constraint.kind == kind:
                values.append(jnp.asarray(constraint.function(*quantities)))
        return jnp.concatenate(values) if values else jnp.zeros((0,))

    def _design_constraint_values(self, densities, kind):
        values = []
        for constraint in self.design_constraints:
            if constraint.kind == kind:
                values.extend(
                    jnp.asarray(constraint.function(density))
                    for density in densities
                )
        return jnp.concatenate(values) if values else jnp.zeros((0,))

    def _build_constrained_evaluator(self):
        num_physical_eq = sum(
            constraint.kind == "eq" for constraint in self.constraints
        )
        num_physical_ineq = len(self.constraints) - num_physical_eq
        num_design_eq = (
            sum(
                constraint.kind == "eq"
                for constraint in self.design_constraints
            )
            * self.num_design_regions
        )
        num_design_ineq = (
            len(self.design_constraints) * self.num_design_regions
            - num_design_eq
        )

        def values(rho):
            quantities = self._quantities_fn(rho)
            densities = self._projected_densities(rho)
            objective = self._objective_from_quantities(quantities)
            equality = jnp.concatenate(
                (
                    self._constraint_values(quantities, "eq"),
                    self._design_constraint_values(densities, "eq"),
                )
            )
            inequality = jnp.concatenate(
                (
                    self._constraint_values(quantities, "ineq"),
                    self._design_constraint_values(densities, "ineq"),
                )
            )
            return jnp.concatenate(
                (objective.reshape((1,)), equality, inequality)
            )

        @jax.jit
        def evaluate(rho):
            values_at_rho, pullback = jax.vjp(values, rho)
            cotangents = jnp.eye(values_at_rho.shape[0], dtype=rho.dtype)
            jacobian = jax.vmap(pullback)(cotangents)[0]
            objective = values_at_rho[0]
            objective_gradient = jacobian[0]
            eq_stop = 1 + num_physical_eq + num_design_eq
            ineq_stop = (
                eq_stop + num_physical_ineq + num_design_ineq
            )
            return (
                objective,
                objective_gradient,
                values_at_rho[1:eq_stop],
                jacobian[1:eq_stop],
                values_at_rho[eq_stop:ineq_stop],
                jacobian[eq_stop:ineq_stop],
            )

        return evaluate

    def _rho_vector(self):
        dtype = self._grid0.coefficients.dtype
        parts = [
            jnp.asarray(region.design_parameters.weights, dtype=dtype)
            for region in self.design_regions
        ]
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts)

    def _split_gradient(self, gradient):
        parts = []
        start = 0
        for size in self.num_design_params:
            parts.append(gradient[start : start + size])
            start += size
        return parts[0] if len(parts) == 1 else parts

    def update_design(self, rho_vector, beta: Optional[float] = None) -> None:
        vectors = list(rho_vector)
        if self.num_design_regions == 1 and np.asarray(vectors).ndim == 1:
            vectors = [vectors]
        if len(vectors) != self.num_design_regions:
            raise ValueError(
                "rho_vector must contain one array per design region."
            )
        beta_changed = False
        for region, values in zip(self.design_regions, vectors):
            region.design_parameters.update_weights(values)
            if (
                beta is not None
                and beta != region.design_parameters.beta
            ):
                region.design_parameters.update_beta(beta)
                beta_changed = True
        if beta_changed:
            self._rebuild()

    def update_beta(self, beta: float) -> None:
        changed = False
        for region in self.design_regions:
            if beta != region.design_parameters.beta:
                region.design_parameters.update_beta(beta)
                changed = True
        if changed:
            self._rebuild()

    def __call__(
        self,
        rho_vector=None,
        need_value: bool = True,
        need_gradient: bool = True,
        beta: Optional[float] = None,
    ):
        if rho_vector is not None:
            self.update_design(rho_vector, beta=beta)
        rho = self._rho_vector()
        if need_value and need_gradient:
            value, gradient = self._value_and_grad(rho)
        elif need_value:
            value = self._loss_fn(rho)
            gradient = None
        elif need_gradient:
            value = None
            gradient = jax.grad(self._loss_fn)(rho)
        else:
            raise ValueError("need_value and need_gradient cannot both be False.")
        if need_value:
            value = float(np.asarray(value))
            self.f_bank.append(value)
        if need_gradient:
            gradient = self._split_gradient(gradient)
        return value, gradient

    def evaluate_quantities(self, rho_vector=None):
        rho = (
            self._rho_vector()
            if rho_vector is None
            else jnp.asarray(rho_vector)
        )
        return tuple(
            np.asarray(value) for value in self._quantities_fn(rho)
        )

    def evaluate_projected_densities(self, rho_vector=None):
        rho = (
            self._rho_vector()
            if rho_vector is None
            else jnp.asarray(rho_vector)
        )
        return tuple(
            np.asarray(value)
            for value in self._projected_densities(rho)
        )

    def evaluate_probes(self, rho_vector=None):
        rho = (
            self._rho_vector()
            if rho_vector is None
            else jnp.asarray(rho_vector)
        )
        grid = self._apply(rho)
        _, probes = simulate_jax_yee_ade_3d_plane_probes(
            grid,
            self._state0,
            self.source.electric_waveform,
            self.source.magnetic_waveform,
            self.source.transverse_profile,
            np.asarray(self.source.polarization_xy, dtype=np.float32),
            electric_source_z=self.source.electric_z_index,
            magnetic_source_z=self.source.magnetic_z_index,
            reflection_probe_z=self.reflection_probe_z,
            transmission_probe_z=self.transmission_probe_z,
        )
        return tuple(np.asarray(probe) for probe in probes)

    def evaluate_field_snapshot(self, rho_vector=None, step=None):
        """Return the full-vector field at one completed time step."""

        rho = (
            self._rho_vector()
            if rho_vector is None
            else jnp.asarray(rho_vector)
        )
        num_steps = int(self.source.electric_waveform.shape[0])
        if step is None:
            step = num_steps
        step = _integral("step", step)
        if not 1 <= step <= num_steps:
            raise ValueError(f"step must lie in [1, {num_steps}].")
        grid = self._apply(rho)
        _, _, snapshots = (
            simulate_jax_yee_ade_3d_plane_probes_with_snapshots(
                grid,
                self._state0,
                self.source.electric_waveform,
                self.source.magnetic_waveform,
                self.source.transverse_profile,
                np.asarray(self.source.polarization_xy, dtype=np.float32),
                electric_source_z=self.source.electric_z_index,
                magnetic_source_z=self.source.magnetic_z_index,
                reflection_probe_z=self.reflection_probe_z,
                transmission_probe_z=self.transmission_probe_z,
                snapshot_steps=(step,),
            )
        )
        return tuple(np.asarray(value[0]) for value in snapshots)

    def get_fdf_funcs(self) -> Tuple[Callable, Callable]:
        def f(x=None):
            rho = self._rho_vector() if x is None else jnp.asarray(x)
            return self._loss_fn(rho)

        def df(x=None):
            rho = self._rho_vector() if x is None else jnp.asarray(x)
            return self._split_gradient(jax.grad(self._loss_fn)(rho))

        return f, df

    def get_constrained_fdfuncs(self):
        def evaluate(x=None):
            rho = self._rho_vector() if x is None else jnp.asarray(x)
            return self._constrained_evaluator(rho)

        return evaluate

    def calculate_fd_gradient(
        self,
        num_gradients: int = 1,
        db: float = 1e-4,
        design_variables_idx: int = 0,
        seed: Optional[int] = 0,
    ):
        if self.num_design_regions != 1:
            raise NotImplementedError(
                "finite-difference checks support one design region."
            )
        rho0 = np.asarray(
            self.design_regions[design_variables_idx].design_parameters.weights
        ).copy()
        num_gradients = int(num_gradients)
        if not 0 < num_gradients <= rho0.size:
            raise ValueError("num_gradients must lie in [1, num_params].")
        indices = np.random.default_rng(seed).choice(
            rho0.size, num_gradients, replace=False
        )
        values = []
        for index in indices:
            plus = rho0.copy()
            minus = rho0.copy()
            plus[index] += db
            minus[index] -= db
            fp = float(np.asarray(self._loss_fn(jnp.asarray(plus))))
            fm = float(np.asarray(self._loss_fn(jnp.asarray(minus))))
            values.append((fp - fm) / (2.0 * db))
        return values, indices


def minimize_planar_binary_ste(problem, latent0, **kwargs):
    """Binary STE entry point for :class:`PlanarPatternInverseDesignProblem`."""

    if not isinstance(problem, PlanarPatternInverseDesignProblem):
        raise TypeError(
            "problem must be a PlanarPatternInverseDesignProblem."
        )
    return minimize_binary_ste(problem, latent0, **kwargs)


# Compatibility aliases for code written against the first public draft.
PlanarDesignRegion3D = PlanarPatternDesignRegion
PlanarInverseDesignProblem3D = PlanarPatternInverseDesignProblem
apply_design_3d = apply_planar_pattern


__all__ = [
    "PlanarPatternDesignRegion",
    "PlanarPatternInverseDesignProblem",
    "PlanarDesignRegion3D",
    "PlanarDesignSpec3D",
    "PlanarInverseDesignProblem3D",
    "apply_planar_pattern",
    "apply_design_3d",
    "minimize_planar_binary_ste",
]
