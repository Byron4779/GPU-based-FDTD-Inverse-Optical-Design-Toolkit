"""FP-MIM example model; not part of the core fdtdz_jax package."""

from .model import DEFAULT_MATERIAL_FILE
from .model import LENGTH_UNIT_M
from .model import PERIOD_M
from .model import PlanarMIMSetup
from .model import TARGET_WAVELENGTH_M
from .model import build_planar_ag_mim_setup
from .model import resample_binary_pattern

__all__ = [
    "DEFAULT_MATERIAL_FILE",
    "LENGTH_UNIT_M",
    "PERIOD_M",
    "PlanarMIMSetup",
    "TARGET_WAVELENGTH_M",
    "build_planar_ag_mim_setup",
    "resample_binary_pattern",
]
