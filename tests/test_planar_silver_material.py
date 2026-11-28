import importlib.util
import json
from pathlib import Path

import numpy as np

from fdtdz_jax import read_material
from fdtdz_jax.materials import DrudePole
from fdtdz_jax.materials import Multipole


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples" / "create_silver_material_hdf5.py"
MATERIAL_FILE = REPO_ROOT / "examples" / "silver_hagemann_1975.h5"
REPORT_FILE = REPO_ROOT / "examples" / "silver_hagemann_1975_fit.json"


def _generator():
    spec = importlib.util.spec_from_file_location(
        "create_silver_material_hdf5", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_silver_hdf5_round_trip_and_material_endpoint():
    material = read_material(MATERIAL_FILE, "silver")
    assert isinstance(material, Multipole)
    assert len(material.poles) == 1
    assert isinstance(material.poles[0], DrudePole)
    target_omega = 2 * np.pi * 80e-9 / 5.63e-6
    epsilon = material.relative_permittivity(np.asarray([target_omega]))[0]
    assert np.isfinite(epsilon.real)
    assert np.isfinite(epsilon.imag)
    assert epsilon.real < -1000.0
    assert epsilon.imag > 100.0


def test_silver_notebook_accuracy_report_is_reproducible(tmp_path):
    generator = _generator()
    material_path = tmp_path / "silver.h5"
    report_path = tmp_path / "silver.json"
    fit, report = generator.create_silver_material_file(
        material_path, report_path
    )
    assert isinstance(fit.material, Multipole)
    assert report["fit"]["maximum_relative_error"] < 0.05
    assert report["fit"]["real_rms_error"] < 20.0
    assert report_path.is_file()
    reloaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert reloaded["source"]["doi"] == "10.1364/JOSA.65.000742"
