"""Post-processing helpers for planar-pattern inverse-design problems."""

import numpy as np

from ..diffraction_3d import diffraction_spectrum_3d


def evaluate_planar_scattering(problem, rho_vector=None):
    """Run independent NumPy diffraction analysis on JAX probe histories."""

    device = problem.evaluate_probes(rho_vector)
    reference = tuple(np.asarray(value) for value in problem.reference_probes)
    return diffraction_spectrum_3d(
        reference[0],
        device[0],
        reference[1],
        device[1],
        problem.grid.dt,
        problem.grid.dx,
        problem.grid.dy,
        background_eps_r=1.0,
        incident_floor=1e-8,
        window="hann",
    )


__all__ = ["evaluate_planar_scattering"]
