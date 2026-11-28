"""Gold-air 2D inverse-design example helpers."""

from .constraints import aspect_ratio_constraints
from .constraints import effective_area_constraints
from .constraints import effective_thickness_constraints
from .constraints import phase_180_constraints
from .model import sparse_random_design

__all__ = [
    "aspect_ratio_constraints",
    "effective_area_constraints",
    "effective_thickness_constraints",
    "phase_180_constraints",
    "sparse_random_design",
]
