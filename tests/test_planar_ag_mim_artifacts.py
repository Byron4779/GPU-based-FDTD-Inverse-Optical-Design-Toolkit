import json
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
PATTERNS = REPO_ROOT / "examples" / "planar_ag_mim_patterns_40x40.npz"
RESULT = REPO_ROOT / "inverse_design_planar_ag_mim_3d.npz"
GRID40_RESULT = (
    REPO_ROOT / "inverse_design_planar_ag_mim_40grid_reference.npz"
)
INITIAL_PATTERN_IMAGE = (
    REPO_ROOT / "examples" / "planar_ag_mim_fig11a_pattern.png"
)
SOURCE_PDF = Path(r"E:\科研资料\逆向设计\示例\oe-34-16-30165.pdf")


def test_literature_patterns_are_binary_and_documented():
    archive = np.load(PATTERNS)
    metadata = json.loads(str(archive["metadata"]))
    expected = {
        "fig8b_bars",
        "fig10a_double_peak",
        "fig11a_double_peak",
    }
    assert set(metadata) == expected
    for name in expected:
        pattern = archive[name]
        assert pattern.shape == (40, 40)
        assert set(np.unique(pattern)).issubset({0, 1})
        assert metadata[name]["figure"]
        assert metadata[name]["crop"]
    assert INITIAL_PATTERN_IMAGE.is_file()


def test_saved_inverse_design_result_is_binary_and_reproduced():
    archive = np.load(RESULT)
    assert bool(archive["success"])
    assert archive["final_objective"] < archive["initial_objective"]
    assert float(archive["replay_error"]) <= 1e-5
    assert float(archive["flat_ag_transmission"]) < 0.1
    for name in ("ste_density_history", "flip_density_history", "final_pattern"):
        density = archive[name]
        assert set(np.unique(density)).issubset({0, 1})
    assert np.all(np.isfinite(archive["electric_snapshot"]))
    assert np.all(np.isfinite(archive["electric_snapshot_v_per_m"]))
    assert float(np.max(archive["electric_snapshot_v_per_m"])) > 0.0
    assert int(archive["field_z_start"]) == 6


def test_original_40_grid_reference_result_is_unchanged_binary():
    archive = np.load(GRID40_RESULT)
    assert bool(archive["success"])
    assert archive["design_grid"].tolist() == [40, 40]
    pattern = archive["pattern"]
    assert pattern.shape == (40, 40)
    assert set(np.unique(pattern)).issubset({0, 1})
    assert 0.0 <= float(archive["absorption"]) <= 1.0


@pytest.mark.skipif(
    not SOURCE_PDF.is_file(),
    reason="the user-supplied reference PDF is not present",
)
def test_pattern_extraction_reproduces_saved_archive(tmp_path):
    import importlib.util

    script = REPO_ROOT / "examples" / "extract_planar_ag_mim_patterns.py"
    spec = importlib.util.spec_from_file_location("extract_patterns", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "patterns.npz"
    patterns, _ = module.extract_patterns(SOURCE_PDF, output)
    saved = np.load(PATTERNS)
    for name, pattern in patterns.items():
        np.testing.assert_array_equal(pattern, saved[name])
