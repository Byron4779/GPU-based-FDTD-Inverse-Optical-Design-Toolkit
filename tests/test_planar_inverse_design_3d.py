import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from fdtdz_jax.inverse_design import DesignParameters
from fdtdz_jax.inverse_design import PlanarDesignRegion3D
from fdtdz_jax.inverse_design import PlanarInverseDesignProblem3D
from fdtdz_jax.inverse_design import PlanarPatternDesignRegion
from fdtdz_jax.inverse_design import PlanarPatternInverseDesignProblem
from fdtdz_jax.inverse_design import ProbeTrace
from fdtdz_jax.inverse_design import SingleFrequencyAbsorption
from fdtdz_jax.inverse_design import SingleFrequencyReflection
from fdtdz_jax.inverse_design import apply_design_3d
from fdtdz_jax.inverse_design import apply_planar_pattern
from fdtdz_jax.inverse_design import build_planar_pattern_problem
from fdtdz_jax.inverse_design.materials_jax import material_coefficients
from fdtdz_jax.jax_yee_ade_3d import jax_material_grid_3d
from fdtdz_jax.materials import Drude
from fdtdz_jax.materials import DrudePole
from fdtdz_jax.materials import Lossless
from fdtdz_jax.materials import Multipole
from fdtdz_jax.metasurface_3d import huygens_plane_source
from fdtdz_jax.simulation_3d import BoundarySpec3D
from fdtdz_jax.simulation_3d import GridSpec3D
from fdtdz_jax.simulation_3d import PlaneWaveSource3D
from fdtdz_jax.simulation_3d import ScatteringMonitor3D
from fdtdz_jax.simulation_3d import Simulation3D
from fdtdz_jax.yee_ade_3d import prepare_material_grid_3d
from fdtdz_jax.yee_ade_3d import prepare_z_cpml


def _silver():
    return Multipole(1.0, (DrudePole(2.0, 0.05),))


def test_planar_pattern_names_keep_draft_aliases():
    assert PlanarDesignRegion3D is PlanarPatternDesignRegion
    assert PlanarInverseDesignProblem3D is PlanarPatternInverseDesignProblem
    assert apply_design_3d is apply_planar_pattern


def test_planar_design_only_modifies_requested_layer():
    shape = (6, 5, 10)
    air = Lossless(1.0)
    spacer = Lossless(2.1)
    silver = _silver()
    ids = np.zeros(shape, dtype=int)
    ids[:, :, 4:6] = 1
    ids[:, :, 6:8] = 2
    grid = prepare_material_grid_3d(
        [air, spacer, silver], ids, dt=0.05, dx=1.0, dy=1.0, dz=0.5
    )
    grid0 = jax_material_grid_3d(grid, dtype=jnp.float64)
    params = DesignParameters(
        grid_size=(4, 3),
        medium1=air,
        medium2=silver,
        weights=np.zeros(12),
        filter_type=None,
        periodic_axes=(0, 1),
        binary_material=True,
    )
    region = PlanarPatternDesignRegion(
        params, x0=1, x1=5, y0=1, y1=4, z0=2, z1=4
    )
    density = np.asarray(
        [
            [0, 1, 0],
            [1, 1, 0],
            [0, 1, 1],
            [0, 0, 1],
        ],
        dtype=float,
    )
    designed = apply_planar_pattern(grid0, density.reshape(-1), region)

    untouched = np.ones(shape, dtype=bool)
    untouched[1:5, 1:4, 2:4] = False
    component_untouched = np.broadcast_to(untouched, grid0.coefficients.shape[:4])
    np.testing.assert_array_equal(
        np.asarray(designed.coefficients)[component_untouched],
        np.asarray(grid0.coefficients)[component_untouched],
    )
    layer_poles = np.asarray(designed.pole_coefficients)[
        :, 1:5, 1:4, 2:4
    ]
    np.testing.assert_array_equal(layer_poles[:, :, :, 0], layer_poles[:, :, :, 1])
    np.testing.assert_array_equal(
        np.asarray(designed.coefficients[:, :, :, 4:8]),
        np.asarray(grid0.coefficients[:, :, :, 4:8]),
    )


def test_planar_design_supports_drude_endpoint():
    shape = (3, 3, 6)
    dt = 0.05
    air = Lossless(1.0)
    drude = Drude(1.0, 2.0, 0.05)
    grid = prepare_material_grid_3d(
        [air, drude],
        np.zeros(shape, dtype=int),
        dt,
        1.0,
        1.0,
        0.5,
    )
    grid0 = jax_material_grid_3d(grid, dtype=jnp.float64)
    params = DesignParameters(
        grid_size=(2, 2),
        medium1=air,
        medium2=drude,
        weights=np.ones(4),
        filter_type=None,
        periodic_axes=(0, 1),
        binary_material=True,
    )
    region = PlanarPatternDesignRegion(
        params, x0=0, x1=2, y0=0, y1=2, z0=2, z1=4
    )
    designed = apply_planar_pattern(grid0, np.ones(4), region)
    expected = material_coefficients(drude, dt, np.float64)
    actual = np.asarray(designed.coefficients[:, :2, :2, 2])
    np.testing.assert_allclose(
        actual,
        np.broadcast_to(expected, actual.shape),
    )
    assert not np.any(np.asarray(designed.multipole_mask[:, :2, :2, 2:4]))


def test_generic_builder_compiles_simulation_and_fixed_material_map():
    shape = (4, 4, 14)
    dt = 0.05
    air = Lossless(1.0)
    simulation = Simulation3D(
        GridSpec3D(shape=shape, spacing=(1.0, 1.0, 0.5), dt=dt),
        BoundarySpec3D(cpml_width=2),
        background=air,
        dtype=np.float64,
    )
    simulation.add_material("spacer", Lossless(2.0))
    simulation.add_material("material", Lossless(4.0))
    simulation.set_source(PlaneWaveSource3D(
        np.sin(np.arange(16) * 0.2),
        z_index=3,
    ))
    simulation.set_monitors(ScatteringMonitor3D(
        reflection_z=4,
        transmission_z=9,
    ))
    material_ids = np.zeros(shape, dtype=np.uint8)
    material_ids[:, :, 7:8] = 1
    material_ids[:, :, 8:9] = 2
    params = DesignParameters(
        grid_size=(4, 4),
        medium1=air,
        medium2=Lossless(4.0),
        weights=np.zeros(16),
        binary_material=True,
        periodic_axes=(0, 1),
    )
    region = PlanarPatternDesignRegion(
        params,
        x0=0,
        x1=4,
        y0=0,
        y1=4,
        z0=6,
        z1=7,
    )
    problem = build_planar_pattern_problem(
        simulation,
        design_regions=[region],
        objective_arguments=[],
        objective_functions=[],
        material_ids=material_ids,
    )
    assert isinstance(problem, PlanarPatternInverseDesignProblem)
    assert problem.grid.shape == shape


def _build_problem():
    shape = (4, 4, 12)
    dt = 0.05
    air = Lossless(1.0)
    silver = _silver()
    cpml = prepare_z_cpml(shape, 2, dt, 0.5)
    grid = prepare_material_grid_3d(
        [air, silver],
        np.zeros(shape, dtype=int),
        dt,
        1.0,
        1.0,
        0.5,
        z_cpml=cpml,
    )
    frequency = 0.08
    time = np.arange(64, dtype=float) * dt
    waveform = np.sin(2 * np.pi * frequency * time) * np.exp(
        -((time - 1.6) / 0.8) ** 2
    )
    source = huygens_plane_source(
        waveform,
        shape,
        z_index=3,
        polarization_xy=(1.0, 0.0),
        direction=1,
    )
    params = DesignParameters(
        grid_size=(4, 4),
        medium1=air,
        medium2=silver,
        weights=np.array(
            [
                0, 1, 0, 0,
                1, 1, 0, 0,
                0, 1, 1, 0,
                0, 0, 1, 1,
            ],
            dtype=float,
        ),
        filter_type=None,
        periodic_axes=(0, 1),
        binary_material=True,
        dx=1.0,
        dy=1.0,
    )
    region = PlanarPatternDesignRegion(
        params, x0=0, x1=4, y0=0, y1=4, z0=6, z1=7
    )
    problem = PlanarPatternInverseDesignProblem(
        grid,
        region,
        source,
        reflection_probe_z=4,
        transmission_probe_z=8,
        objective_arguments=[
            SingleFrequencyReflection(frequency, dt)
        ],
        objective_functions=[lambda reflection: reflection],
    )
    return problem


def test_planar_binary_forward_and_gradient_are_finite():
    problem = _build_problem()
    projected = problem.evaluate_projected_densities()[0]
    np.testing.assert_array_equal(np.unique(projected), np.array([0.0, 1.0]))
    value, gradient = problem(need_value=True, need_gradient=True)
    assert np.isfinite(value)
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert np.linalg.norm(np.asarray(gradient)) > 0.0


def test_continuous_planar_3d_gradient_matches_finite_difference():
    shape = (4, 4, 12)
    dt = 0.05
    air = Lossless(1.0)
    dielectric = Lossless(3.0)
    cpml = prepare_z_cpml(shape, 2, dt, 0.5)
    grid = prepare_material_grid_3d(
        [air],
        np.zeros(shape, dtype=int),
        dt,
        1.0,
        1.0,
        0.5,
        z_cpml=cpml,
    )
    frequency = 0.08
    time = np.arange(64, dtype=float) * dt
    waveform = np.sin(2 * np.pi * frequency * time) * np.exp(
        -((time - 1.6) / 0.8) ** 2
    )
    source = huygens_plane_source(
        waveform,
        shape,
        z_index=3,
        polarization_xy=(1.0, 0.0),
        direction=1,
    )
    params = DesignParameters(
        grid_size=(4, 4),
        medium1=air,
        medium2=dielectric,
        weights=np.linspace(0.2, 0.8, 16),
        filter_type=None,
        periodic_axes=(0, 1),
        dx=1.0,
        dy=1.0,
    )
    region = PlanarPatternDesignRegion(
        params, x0=0, x1=4, y0=0, y1=4, z0=6, z1=7
    )
    problem = PlanarPatternInverseDesignProblem(
        grid,
        region,
        source,
        reflection_probe_z=4,
        transmission_probe_z=8,
        objective_arguments=[ProbeTrace("transmission")],
        objective_functions=[
            lambda transmission: jnp.mean(jnp.abs(transmission) ** 2)
        ],
    )
    rho = np.asarray(params.weights)
    analytic = np.asarray(problem.get_fdf_funcs()[1](rho)).reshape(-1)
    finite_difference, indices = problem.calculate_fd_gradient(
        num_gradients=2,
        db=1e-5,
        seed=3,
    )
    assert np.max(np.abs(analytic[indices])) > 1e-8
    np.testing.assert_allclose(
        analytic[indices],
        finite_difference,
        rtol=2e-4,
        atol=1e-5,
    )


def test_reference_normalized_reflection_indices_are_bounded():
    frequency, dt = 0.1, 0.05
    time = np.arange(32, dtype=float) * dt
    carrier = np.cos(2 * np.pi * frequency * time)
    reference = np.zeros((32, 2, 2, 2))
    reference[:, 0] = 0.5 * carrier[:, None, None]
    device = 0.25 * reference
    outputs = {
        "reflection": device,
        "reference_reflection": reference,
        "transmission": 0.01 * reference,
        "reference_transmission": reference,
    }
    reflection = SingleFrequencyReflection(frequency, dt)(outputs)
    absorption = SingleFrequencyAbsorption(frequency, dt)(outputs)
    np.testing.assert_allclose(np.asarray(reflection), 0.5625, rtol=1e-5)
    assert np.isfinite(np.asarray(absorption))
    assert 0.0 <= float(absorption) <= 1.0
