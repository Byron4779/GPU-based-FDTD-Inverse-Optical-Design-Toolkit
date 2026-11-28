"""Gold-air wire-grid shape constraints."""

import math
from typing import Tuple

import jax.numpy as jnp

from fdtdz_jax.inverse_design import DesignConstraint
from fdtdz_jax.inverse_design import phase_constraints


def phase_180_constraints(
    amplitude_floor=1e-6,
    power_limit=1.0,
):
    """Return the 180-degree constraints used by the gold example."""

    return phase_constraints(
        target_phase_degrees=180.0,
        amplitude_floor=amplitude_floor,
        power_limit=power_limit,
    )


def effective_thickness_constraints(
    minimum: float,
    maximum: float,
) -> Tuple[DesignConstraint, ...]:
    """Constrain vertical effective thickness for the wire-grid orientation."""

    minimum = float(minimum)
    maximum = float(maximum)
    if (
        not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum < 0.0
        or minimum > maximum
    ):
        raise ValueError(
            "effective thickness bounds must satisfy 0 <= minimum <= maximum."
        )
    return (
        DesignConstraint(
            function=lambda rho: jnp.sum(jnp.mean(rho, axis=0)) - minimum,
            kind="ineq",
            name="effective_thickness_min",
        ),
        DesignConstraint(
            function=lambda rho: maximum - jnp.sum(jnp.mean(rho, axis=0)),
            kind="ineq",
            name="effective_thickness_max",
        ),
    )


def effective_area_constraints(
    minimum: float,
    maximum: float,
) -> Tuple[DesignConstraint, ...]:
    """Constrain total projected area for the gold example."""

    minimum = float(minimum)
    maximum = float(maximum)
    if (
        not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum < 0.0
        or minimum > maximum
    ):
        raise ValueError(
            "effective area bounds must satisfy 0 <= minimum <= maximum."
        )
    return (
        DesignConstraint(
            function=lambda rho: jnp.sum(rho) - minimum,
            kind="ineq",
            name="effective_area_min",
        ),
        DesignConstraint(
            function=lambda rho: maximum - jnp.sum(rho),
            kind="ineq",
            name="effective_area_max",
        ),
    )


def aspect_ratio_constraints(
    minimum: float,
    maximum: float,
) -> Tuple[DesignConstraint, ...]:
    """Constrain width/thickness for the gold example's coordinate axes."""

    minimum = float(minimum)
    maximum = float(maximum)
    if (
        not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum <= 0.0
        or minimum > maximum
    ):
        raise ValueError(
            "aspect ratio bounds must satisfy 0 < minimum <= maximum."
        )

    def ratio(rho):
        thickness = jnp.sum(jnp.mean(rho, axis=0))
        width = jnp.sum(jnp.mean(rho, axis=1))
        return width / jnp.maximum(thickness, jnp.asarray(1e-12))

    return (
        DesignConstraint(
            function=lambda rho: ratio(rho) - minimum,
            kind="ineq",
            name="aspect_ratio_min",
        ),
        DesignConstraint(
            function=lambda rho: maximum - ratio(rho),
            kind="ineq",
            name="aspect_ratio_max",
        ),
    )


__all__ = [
    "aspect_ratio_constraints",
    "effective_area_constraints",
    "effective_thickness_constraints",
    "phase_180_constraints",
]
