import importlib.util
import json
import os
from pathlib import Path

import fdtdz_jax


ROOT = Path(__file__).resolve().parents[1]


def test_core_package_has_no_device_recipe_exports():
    assert importlib.util.find_spec("fdtdz_jax.planar_mim") is None
    for name in (
        "build_planar_ag_mim_setup",
        "resample_binary_pattern",
        "sparse_random_design",
        "phase_180_constraints",
    ):
        assert not hasattr(fdtdz_jax, name)


def test_example_models_are_importable_outside_core_package():
    from examples.complex_permittivity_3d.model import build_analytic_setup
    from examples.inverse_design_2d_gold import sparse_random_design
    from examples.planar_ag_mim import build_planar_ag_mim_setup

    assert sparse_random_design((4, 3), seed=1).shape == (4, 3)
    assert callable(build_planar_ag_mim_setup)
    setup = build_analytic_setup()
    assert setup.simulation.grid.shape == (32, 32, 384)


def test_mim_runtime_platform_selection(monkeypatch):
    from examples.planar_ag_mim.runtime import configure_jax_platform
    from examples.planar_ag_mim.runtime import has_cuda_device

    monkeypatch.delenv("FDTDZ_MIM_PLATFORM", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    assert configure_jax_platform() == "cuda"
    assert os.environ["JAX_PLATFORMS"] == "cuda"

    monkeypatch.setenv("FDTDZ_MIM_PLATFORM", "cpu")
    assert configure_jax_platform() == "cpu"
    assert os.environ["JAX_PLATFORMS"] == "cpu"

    class FakeCuda:
        def __str__(self):
            return "CudaDevice(id=0)"

    class FakeCpu:
        def __str__(self):
            return "CpuDevice(id=0)"

    assert has_cuda_device([FakeCuda()])
    assert not has_cuda_device([FakeCpu()])


def test_complex_permittivity_notebooks_use_shared_model():
    for name in (
        "complex-permittivity-metasurface-3d.ipynb",
        "complex-permittivity-metasurface-3d-hdf5.ipynb",
    ):
        notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )
        assert "examples.complex_permittivity_3d.model import" in source
        assert "base_simulation = Simulation3D" not in source
