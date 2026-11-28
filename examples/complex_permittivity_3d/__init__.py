"""Shared model for the 3D complex-permittivity example notebooks."""

from .model import ComplexPermittivitySetup
from .model import build_analytic_setup
from .model import build_hdf5_setup

__all__ = [
    "ComplexPermittivitySetup",
    "build_analytic_setup",
    "build_hdf5_setup",
]
