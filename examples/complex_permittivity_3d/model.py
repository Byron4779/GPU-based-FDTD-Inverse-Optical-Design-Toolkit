"""Gold cylinder on a substrate: shared 3D complex-permittivity example."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fdtdz_jax import BoundarySpec3D
from fdtdz_jax import CylinderZ3D
from fdtdz_jax import GridSpec3D
from fdtdz_jax import Layer3D
from fdtdz_jax import Lossless
from fdtdz_jax import Multipole
from fdtdz_jax import PhysicalScale
from fdtdz_jax import PlaneWaveSource3D
from fdtdz_jax import ScatteringMonitor3D
from fdtdz_jax import Simulation3D
from fdtdz_jax import read_material


BASE_GRID_SHAPE = (8, 8, 96)
GRID_REFINEMENT = 4
DT = 0.45
NUM_STEPS = 240
LENGTH_UNIT_M = 48e-9
SOURCE_WAVELENGTH_M = 800e-9
BASE_DISPLAY_Z_INDEX = 50
BASE_DISPLAY_SNAPSHOT_STEP = 120

GOLD_EPS_INF = 1.0
GOLD_PLASMA_ENERGY_EV = 9.03
GOLD_DRUDE_STRENGTH = 0.760
GOLD_DRUDE_WIDTH_EV = 0.053
GOLD_LORENTZ_PARAMETERS = (
    (0.024, 0.415, 0.241),
    (0.010, 0.830, 0.345),
    (0.071, 2.969, 0.870),
    (0.601, 4.304, 2.494),
    (4.384, 13.32, 2.214),
)


@dataclass(frozen=True)
class ComplexPermittivitySetup:
    physical_scale: PhysicalScale
    gold: object
    base_simulation: Simulation3D
    simulation: Simulation3D
    source_frequency: float
    source_wavelength_m: float
    gold_eps_at_source: complex
    display_z_index: int
    display_snapshot_step: int


def gaussian_pulse(num_steps, dt, frequency, center=18.0, width=6.0):
    """Short Gaussian-modulated sine pulse used by both example variants."""

    time = np.arange(num_steps) * dt
    return np.exp(-0.5 * ((time - center) / width) ** 2) * np.sin(
        2.0 * np.pi * frequency * (time - center)
    )


def analytic_gold(physical_scale):
    """Return the Rakić-1998 Lorentz-Drude gold material."""

    return Multipole(GOLD_EPS_INF, (
        physical_scale.drude_pole_from_ev(
            plasma_energy_ev=(
                np.sqrt(GOLD_DRUDE_STRENGTH) * GOLD_PLASMA_ENERGY_EV
            ),
            collision_energy_ev=GOLD_DRUDE_WIDTH_EV,
        ),
        *(
            physical_scale.lorentz_pole_from_ev(
                delta_eps=(
                    strength * (GOLD_PLASMA_ENERGY_EV / resonance_ev) ** 2
                ),
                resonance_energy_ev=resonance_ev,
                damping_delta_energy_ev=width_ev / 2.0,
            )
            for strength, resonance_ev, width_ev
            in GOLD_LORENTZ_PARAMETERS
        ),
    ))


def _build_setup(gold):
    physical_scale = PhysicalScale(length_unit_m=LENGTH_UNIT_M)
    source_frequency = float(
        1.0 / physical_scale.wavelength(SOURCE_WAVELENGTH_M)
    )
    source_omega = 2.0 * np.pi * source_frequency
    gold_eps = complex(gold.relative_permittivity(source_omega))
    air = Lossless(1.0)
    substrate = Lossless(2.25)
    waveform = gaussian_pulse(NUM_STEPS, DT, source_frequency)

    base_simulation = Simulation3D(
        GridSpec3D(
            shape=BASE_GRID_SHAPE,
            spacing=(1.0, 1.0, 1.0),
            dt=DT,
        ),
        BoundarySpec3D(cpml_width=12, target_reflection=1e-8),
        background=air,
        background_name="air",
        backend="jax",
        dtype=np.float32,
    )
    base_simulation.add_material("substrate", substrate)
    base_simulation.add_material("gold", gold)
    base_simulation.add_geometry(Layer3D(
        z_min=47.0, z_max=50.0, material="substrate"
    ))
    base_simulation.add_geometry(CylinderZ3D(
        center_xy=(4.0, 4.0),
        radius=2.4,
        z_center=48.5,
        height=3.0,
        material="gold",
    ))
    base_simulation.set_source(PlaneWaveSource3D(
        waveform,
        z_index=20,
        polarization_xy=(1.0, 0.0),
        direction=1,
    ))
    base_simulation.set_monitors(ScatteringMonitor3D(
        reflection_z=32,
        transmission_z=72,
        snapshot_steps=(BASE_DISPLAY_SNAPSHOT_STEP,),
    ))
    simulation = base_simulation.refined(GRID_REFINEMENT)
    return ComplexPermittivitySetup(
        physical_scale=physical_scale,
        gold=gold,
        base_simulation=base_simulation,
        simulation=simulation,
        source_frequency=source_frequency,
        source_wavelength_m=SOURCE_WAVELENGTH_M,
        gold_eps_at_source=gold_eps,
        display_z_index=BASE_DISPLAY_Z_INDEX * GRID_REFINEMENT,
        display_snapshot_step=BASE_DISPLAY_SNAPSHOT_STEP * GRID_REFINEMENT,
    )


def build_analytic_setup():
    scale = PhysicalScale(length_unit_m=LENGTH_UNIT_M)
    return _build_setup(analytic_gold(scale))


def build_hdf5_setup(path):
    return _build_setup(read_material(Path(path), "gold"))


__all__ = [
    "ComplexPermittivitySetup",
    "GOLD_DRUDE_STRENGTH",
    "GOLD_DRUDE_WIDTH_EV",
    "GOLD_EPS_INF",
    "GOLD_LORENTZ_PARAMETERS",
    "GOLD_PLASMA_ENERGY_EV",
    "build_analytic_setup",
    "build_hdf5_setup",
]
