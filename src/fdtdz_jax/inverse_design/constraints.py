"""Scalar and projected-density constraints for inverse design."""

from dataclasses import dataclass
import math
from typing import Callable, Optional, Tuple

import jax.numpy as jnp


@dataclass(frozen=True)
class ScalarConstraint:
    """One scalar constraint evaluated from the objective quantities.

    ``function`` receives the same positional arguments as entries in
    ``InverseDesignProblem.objective_functions``. Equality constraints target
    zero. Inequality constraints use the SciPy convention ``>= 0``.
    """

    function: Callable
    kind: str
    name: str = ""

    def __post_init__(self):
        if not callable(self.function):
            raise TypeError("constraint function must be callable.")
        if self.kind not in ("eq", "ineq"):
            raise ValueError("constraint kind must be 'eq' or 'ineq'.")
        if not isinstance(self.name, str):
            raise TypeError("constraint name must be a string.")


@dataclass(frozen=True)
class DesignConstraint:
    """One scalar constraint evaluated from a projected density field.

    The constraint is evaluated once per design region. ``function`` receives
    that region's ``rho_projected`` with shape ``(nx, ny)``. Equality
    constraints target zero; inequality constraints use the SciPy convention
    ``>= 0``.
    """

    function: Callable
    kind: str
    name: str = ""

    def __post_init__(self):
        if not callable(self.function):
            raise TypeError("design constraint function must be callable.")
        if self.kind not in ("eq", "ineq"):
            raise ValueError("design constraint kind must be 'eq' or 'ineq'.")
        if not isinstance(self.name, str):
            raise TypeError("design constraint name must be a string.")


def phase_constraints(
    target_phase_degrees: float,
    amplitude_floor: float = 1e-6,
    power_limit: float = 1.0,
) -> Tuple[ScalarConstraint, ScalarConstraint, ScalarConstraint]:
    """Return constraints for a target phase and passive transmission.

    The equality is the wrapped complex phase residual. A minimum-amplitude
    inequality rejects zero transmission, and the third constraint bounds
    transmitted power.
    """

    target_phase_degrees = float(target_phase_degrees)
    amplitude_floor = float(amplitude_floor)
    power_limit = float(power_limit)
    if not math.isfinite(target_phase_degrees):
        raise ValueError("target_phase_degrees must be finite.")
    if not math.isfinite(amplitude_floor) or amplitude_floor <= 0.0:
        raise ValueError("amplitude_floor must be finite and positive.")
    if not math.isfinite(power_limit) or power_limit <= 0.0:
        raise ValueError("power_limit must be finite and positive.")

    target = jnp.asarray(target_phase_degrees * math.pi / 180.0)
    return (
        ScalarConstraint(
            function=lambda transmission, *_quantities: (
                1.0 - jnp.cos(jnp.angle(transmission) - target)
            ),
            kind="eq",
            name="phase_target",
        ),
        ScalarConstraint(
            function=lambda transmission, *_quantities: (
                jnp.abs(transmission) - amplitude_floor
            ),
            kind="ineq",
            name="transmission_amplitude_floor",
        ),
        ScalarConstraint(
            function=lambda transmission, *_quantities: (
                power_limit - jnp.abs(transmission) ** 2
            ),
            kind="ineq",
            name="transmission_power_upper_bound",
        ),
    )


def material_volume_fraction_constraints(
    minimum: float = 0.0,
    maximum: Optional[float] = 1.0,
) -> Tuple[DesignConstraint, ...]:
    """Constrain ``mean(rho_projected)`` to a closed interval."""

    minimum = float(minimum)
    maximum = 1.0 if maximum is None else float(maximum)
    if not math.isfinite(minimum) or not 0.0 <= minimum <= 1.0:
        raise ValueError("minimum volume fraction must be in [0, 1].")
    if not math.isfinite(maximum) or not 0.0 <= maximum <= 1.0:
        raise ValueError("maximum volume fraction must be in [0, 1].")
    if minimum > maximum:
        raise ValueError("minimum volume fraction exceeds maximum.")

    constraints = [
        DesignConstraint(
            function=lambda rho_projected: (
                jnp.mean(rho_projected) - minimum
            ),
            kind="ineq",
            name="material_volume_fraction_min",
        )
    ]
    if maximum < 1.0:
        constraints.append(
            DesignConstraint(
                function=lambda rho_projected: (
                    maximum - jnp.mean(rho_projected)
                ),
                kind="ineq",
                name="material_volume_fraction_max",
            )
        )
    return tuple(constraints)


metal_volume_fraction_constraints = material_volume_fraction_constraints


__all__ = [
    "DesignConstraint",
    "ScalarConstraint",
    "metal_volume_fraction_constraints",
    "material_volume_fraction_constraints",
    "phase_constraints",
]
