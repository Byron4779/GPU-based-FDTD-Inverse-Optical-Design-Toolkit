"""Concrete FP-MIM device model for the planar-pattern example."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fdtdz_jax import BoundarySpec3D
from fdtdz_jax import GridSpec3D
from fdtdz_jax import Lossless
from fdtdz_jax import PlaneWaveSource3D
from fdtdz_jax import ScatteringMonitor3D
from fdtdz_jax import Simulation3D
from fdtdz_jax import read_material
from fdtdz_jax.inverse_design import DesignParameters
from fdtdz_jax.inverse_design import PlanarPatternDesignRegion
from fdtdz_jax.inverse_design import PlanarPatternInverseDesignProblem
from fdtdz_jax.inverse_design import SingleFrequencyAbsorption
from fdtdz_jax.inverse_design import SingleFrequencyReflection
from fdtdz_jax.inverse_design import SingleFrequencyTransmissionPower
from fdtdz_jax.inverse_design import build_planar_pattern_problem
from fdtdz_jax.metasurface_2d import gaussian_sine_pulse


EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
LENGTH_UNIT_M = 80e-9
PERIOD_M = 3.2e-6
TARGET_WAVELENGTH_M = 5.63e-6
DEFAULT_MATERIAL_FILE = EXAMPLE_ROOT / "silver_hagemann_1975.h5"


@dataclass(frozen=True)
class PlanarMIMSetup:
    """Fixed MIM stack, source, monitor planes, and inverse-design problem."""

    problem: PlanarPatternInverseDesignProblem
    simulation: Simulation3D
    material_ids: np.ndarray
    air: Lossless
    silica: Lossless
    silver: object
    design_region: PlanarPatternDesignRegion
    target_wavelength_m: float
    target_frequency: float
    dt: float
    dx: float
    dy: float
    dz: float


def resample_binary_pattern(pattern, grid_size):
    """Resample a periodic binary image at nearest target cell centers."""

    pattern = np.asarray(pattern)
    if pattern.ndim != 2 or not np.all((pattern == 0) | (pattern == 1)):
        raise ValueError("pattern must be a two-dimensional binary array.")
    grid_size = tuple(int(value) for value in grid_size)
    if len(grid_size) != 2 or min(grid_size) < 1:
        raise ValueError("grid_size must contain two positive integers.")
    if grid_size == pattern.shape:
        return pattern.astype(np.float64, copy=True)
    source_nx, source_ny = pattern.shape
    target_nx, target_ny = grid_size
    x = (np.arange(target_nx) + 0.5) * source_nx / target_nx
    y = (np.arange(target_ny) + 0.5) * source_ny / target_ny
    return pattern[
        np.floor(x).astype(int)[:, None],
        np.floor(y).astype(int)[None, :],
    ].astype(np.float64)


def build_planar_ag_mim_setup(
    pattern,
    *,
    design_grid_size=None,
    material_file=DEFAULT_MATERIAL_FILE,
    target_wavelength_m=TARGET_WAVELENGTH_M,
    num_steps=None,
    dt=None,
):
    """Build the Ag/SiO2/Ag FP-MIM example on a generic Simulation3D."""

    pattern = np.asarray(pattern)
    if design_grid_size is None:
        design_grid_size = pattern.shape
    nx, ny = (int(value) for value in design_grid_size)
    if nx != ny:
        raise ValueError("this example uses an equal x-y smoke grid.")
    pattern = resample_binary_pattern(pattern, (nx, ny))

    silver = read_material(material_file, "silver")
    air = Lossless(1.0)
    silica = Lossless(2.1)
    dx = PERIOD_M / (nx * LENGTH_UNIT_M)
    dy = PERIOD_M / (ny * LENGTH_UNIT_M)
    dz = 0.625
    if dt is None:
        dt = 0.1
    shape = (nx, ny, 28)
    material_ids = np.zeros(shape, dtype=np.uint8)
    material_ids[:, :, 12:16] = 1
    material_ids[:, :, 16:18] = 2

    simulation = Simulation3D(
        GridSpec3D(shape=shape, spacing=(dx, dy, dz), dt=dt),
        BoundarySpec3D(cpml_width=4, target_reflection=1e-6),
        background=air,
        background_name="air",
        backend="jax",
        dtype=np.float64,
    )
    simulation.add_material("silica", silica)
    simulation.add_material("silver", silver)

    target_frequency = LENGTH_UNIT_M / float(target_wavelength_m)
    if num_steps is None:
        num_steps = 800
    center_time = 0.55 * int(num_steps) * dt
    width = max(4.0 * dt, center_time / 2.5)
    waveform = gaussian_sine_pulse(
        int(num_steps),
        dt,
        center_time=center_time,
        width=width,
        frequency=target_frequency,
        dtype=np.float64,
    )
    simulation.set_source(PlaneWaveSource3D(
        waveform,
        z_index=5,
        polarization_xy=(1.0, 0.0),
        direction=1,
    ))
    simulation.set_monitors(ScatteringMonitor3D(
        reflection_z=6,
        transmission_z=21,
    ))

    parameters = DesignParameters(
        grid_size=(nx, ny),
        medium1=air,
        medium2=silver,
        weights=pattern.reshape(-1),
        beta=0.0,
        eta=0.5,
        p=1.0,
        filter_type=None,
        dx=dx,
        dy=dy,
        periodic_axes=(0, 1),
        binary_material=True,
    )
    region = PlanarPatternDesignRegion(
        parameters,
        x0=0,
        x1=nx,
        y0=0,
        y1=ny,
        z0=10,
        z1=12,
    )
    problem = build_planar_pattern_problem(
        simulation,
        design_regions=[region],
        objective_arguments=[
            SingleFrequencyAbsorption(target_frequency, dt, window="hann"),
            SingleFrequencyReflection(target_frequency, dt, window="hann"),
            SingleFrequencyTransmissionPower(
                target_frequency, dt, window="hann"
            ),
        ],
        objective_functions=[
            lambda absorption, reflection, transmission: -absorption
        ],
        material_ids=material_ids,
        dtype=np.float64,
    )
    return PlanarMIMSetup(
        problem=problem,
        simulation=simulation,
        material_ids=material_ids,
        air=air,
        silica=silica,
        silver=silver,
        design_region=region,
        target_wavelength_m=float(target_wavelength_m),
        target_frequency=target_frequency,
        dt=dt,
        dx=dx,
        dy=dy,
        dz=dz,
    )


__all__ = [
    "DEFAULT_MATERIAL_FILE",
    "LENGTH_UNIT_M",
    "PERIOD_M",
    "PlanarMIMSetup",
    "TARGET_WAVELENGTH_M",
    "build_planar_ag_mim_setup",
    "resample_binary_pattern",
]
