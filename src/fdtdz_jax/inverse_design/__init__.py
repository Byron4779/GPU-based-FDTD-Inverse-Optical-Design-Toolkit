"""Inverse-design interface for the JAX ADE solvers.

The public API mirrors Meep's ``meep.adjoint`` module (``OptimizationProblem``,
``ObjectiveQuantity``, ``DesignRegion``, ``MaterialGrid``-style design
parameters) so scripts written against Meep's adjoint interface map directly
onto this package.  The underlying gradient mechanism is JAX autodiff through
the existing differentiable ``fdtdz_jax`` Yee-ADE solvers.
"""

from .builder import build_planar_pattern_problem
from .analysis import evaluate_planar_scattering
from .materials_jax import coefficients_from_design
from .materials_jax import interpolate_coefficients
from .constraints import DesignConstraint
from .constraints import ScalarConstraint
from .constraints import metal_volume_fraction_constraints
from .constraints import material_volume_fraction_constraints
from .constraints import phase_constraints
from .objectives import ObjectiveQuantity
from .objectives import ProbeEnergy
from .objectives import ProbeTrace
from .objectives import SingleFrequencyAbsorption
from .objectives import SingleFrequencyReflection
from .objectives import SingleFrequencyTransmission
from .objectives import SingleFrequencyTransmissionPower
from .objectives import single_frequency_amplitude
from .objectives import single_frequency_plane_amplitude
from .optimize import minimize_lbfgsb
from .optimize import BinaryFlipStepRecord
from .optimize import BinaryStepRecord
from .optimize import binary_flip_local_search
from .optimize import minimize_binary_ste
from .optimize import minimize_slsqp
from .optimize import minimize_slsqp_beta_continuation
from .parameterization import DesignParameters
from .parameterization import binary_straight_through
from .parameterization import conic_filter
from .parameterization import cylindrical_filter
from .parameterization import gaussian_filter
from .parameterization import tanh_projection
from .problem import DesignGeometryLimits
from .problem import DesignRegion
from .problem import InverseDesignProblem
from .planar_problem import PlanarPatternDesignRegion
from .planar_problem import PlanarPatternInverseDesignProblem
from .planar_problem import PlanarDesignRegion3D
from .planar_problem import PlanarInverseDesignProblem3D
from .planar_problem import apply_planar_pattern
from .planar_problem import apply_design_3d
from .planar_problem import minimize_planar_binary_ste
from .validation import binary_topology_metrics
from .validation import density_metrics
from .validation import phase_error_degrees
from .validation import transmission_metrics

__all__ = [
    "DesignConstraint",
    "DesignParameters",
    "DesignGeometryLimits",
    "DesignRegion",
    "InverseDesignProblem",
    "ObjectiveQuantity",
    "ProbeEnergy",
    "ProbeTrace",
    "PlanarPatternDesignRegion",
    "PlanarPatternInverseDesignProblem",
    "PlanarDesignRegion3D",
    "PlanarInverseDesignProblem3D",
    "ScalarConstraint",
    "SingleFrequencyAbsorption",
    "SingleFrequencyReflection",
    "SingleFrequencyTransmission",
    "SingleFrequencyTransmissionPower",
    "apply_planar_pattern",
    "apply_design_3d",
    "binary_straight_through",
    "binary_topology_metrics",
    "BinaryFlipStepRecord",
    "BinaryStepRecord",
    "binary_flip_local_search",
    "build_planar_pattern_problem",
    "coefficients_from_design",
    "conic_filter",
    "cylindrical_filter",
    "density_metrics",
    "evaluate_planar_scattering",
    "gaussian_filter",
    "interpolate_coefficients",
    "minimize_lbfgsb",
    "minimize_planar_binary_ste",
    "minimize_binary_ste",
    "minimize_slsqp",
    "minimize_slsqp_beta_continuation",
    "material_volume_fraction_constraints",
    "metal_volume_fraction_constraints",
    "phase_constraints",
    "phase_error_degrees",
    "single_frequency_amplitude",
    "single_frequency_plane_amplitude",
    "tanh_projection",
    "transmission_metrics",
]
