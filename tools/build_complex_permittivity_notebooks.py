"""Build the two shared-model complex-permittivity 3D notebooks."""

from pathlib import Path

import nbformat


REPO_ROOT = Path(__file__).resolve().parents[1]


GPU_CHECK = r"""
from pathlib import Path
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

import jax


def find_repo_root():
    configured = os.environ.get("FDTDZ_REPO_ROOT")
    candidates = [] if configured is None else [Path(configured)]
    candidates += [Path.cwd(), Path.cwd() / "fdtdz", *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / "src" / "fdtdz_jax").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "找不到 src/fdtdz_jax；请在项目目录启动 Jupyter，"
        "或设置 FDTDZ_REPO_ROOT。"
    )


REPO_ROOT = find_repo_root()
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

gpu_devices = [
    device for device in jax.devices()
    if device.platform in ("gpu", "cuda", "rocm")
]
print("Python:", sys.executable)
print("JAX devices:", jax.devices())
if not gpu_devices:
    raise RuntimeError("当前 kernel 未检测到 GPU。")
"""


ANALYTIC_RUN = r"""
import numpy as np

from examples.complex_permittivity_3d.model import (
    GOLD_DRUDE_STRENGTH,
    GOLD_DRUDE_WIDTH_EV,
    GOLD_EPS_INF,
    GOLD_LORENTZ_PARAMETERS,
    GOLD_PLASMA_ENERGY_EV,
    build_analytic_setup,
)

setup = build_analytic_setup()
print(
    f"Au at {setup.source_wavelength_m * 1e9:.0f} nm: "
    f"{setup.gold_eps_at_source.real:.4f}"
    f"{setup.gold_eps_at_source.imag:+.4f}i"
)
result = setup.simulation.run(window="hann")
"""


HDF5_RUN = r"""
import numpy as np

from examples.complex_permittivity_3d.model import build_hdf5_setup

gold_material_file = REPO_ROOT / "examples" / "gold_rakic_1998.h5"
setup = build_hdf5_setup(gold_material_file)
print("Loaded Au material:", gold_material_file)
print("Pole count:", len(setup.gold.poles))
print(
    f"Au at {setup.source_wavelength_m * 1e9:.0f} nm: "
    f"{setup.gold_eps_at_source.real:.4f}"
    f"{setup.gold_eps_at_source.imag:+.4f}i"
)
result = setup.simulation.run(window="hann")
"""


PLOT = r"""
import matplotlib.pyplot as plt

field = result.snapshot_field("Ex")[0, :, :, setup.display_z_index]
field_limit = max(float(np.max(np.abs(field))), np.finfo(float).eps)
extent = (
    0.0,
    float(setup.physical_scale.metres(result.grid.extent[1])) * 1e9,
    0.0,
    float(setup.physical_scale.metres(result.grid.extent[0])) * 1e9,
)
gold_id = result.material_names.index("gold")
gold_mask = result.material_ids[0, :, :, setup.display_z_index] == gold_id

plt.figure(figsize=(8, 8))
field_image = plt.imshow(
    field,
    origin="lower",
    aspect="equal",
    cmap="bwr",
    vmin=-field_limit,
    vmax=field_limit,
    extent=extent,
    interpolation="none",
)
plt.contour(
    gold_mask,
    levels=(0.5,),
    colors="black",
    linewidths=1.2,
    origin="lower",
    extent=extent,
)
plt.title(
    f"Ex at z="
    f"{float(setup.physical_scale.metres(setup.display_z_index * result.grid.dz)) * 1e9:.1f} nm"
)
plt.xlabel("y (nm)")
plt.ylabel("x (nm)")
plt.colorbar(field_image, label="Ex")
plt.show()
"""


SAVE = r"""
OUTPUT_DIRECTORY = REPO_ROOT / "outputs"
OUTPUT_DIRECTORY.mkdir(exist_ok=True)
output_file = OUTPUT_DIRECTORY / OUTPUT_NAME
np.savez_compressed(
    output_file,
    length_unit_m=setup.physical_scale.length_unit_m,
    time_unit_s=setup.physical_scale.time_unit_s,
    grid_spacing=np.asarray(result.grid.spacing),
    dt=result.grid.dt,
    source_wavelength_m=setup.source_wavelength_m,
    material_names=np.asarray(result.material_names),
    gold_eps_at_source=np.asarray(setup.gold_eps_at_source),
    material_ids=result.material_ids,
    snapshot_steps=result.snapshots.steps,
    snapshot_electric=result.snapshots.electric,
    final_electric=result.final_state.electric,
    final_magnetic=result.final_state.magnetic,
    final_displacement=result.final_state.displacement,
    final_polarization=result.final_polarization(),
)
print("已保存:", output_file)
"""


def build_notebook(title, description, run_cell, output_name):
    notebook = nbformat.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    notebook.cells = [
        nbformat.v4.new_markdown_cell(f"# {title}\n\n{description}"),
        nbformat.v4.new_markdown_cell("## 1. 系统与 GPU 检查"),
        nbformat.v4.new_code_cell(GPU_CHECK),
        nbformat.v4.new_markdown_cell("## 2. 共用器件模型与仿真"),
        nbformat.v4.new_code_cell(run_cell.strip()),
        nbformat.v4.new_markdown_cell("## 3. 截面电场"),
        nbformat.v4.new_code_cell(PLOT.strip()),
        nbformat.v4.new_markdown_cell("## 4. 保存结果"),
        nbformat.v4.new_code_cell(
            SAVE.replace("OUTPUT_NAME", repr(output_name)).strip()
        ),
    ]
    return notebook


def main():
    analytic = build_notebook(
        "三维金超表面：解析 Lorentz-Drude 材料",
        "器件几何、材料、波源与监视面由共享的示例模型文件提供。",
        ANALYTIC_RUN,
        "metasurface_3d_result.npz",
    )
    hdf5 = build_notebook(
        "三维金超表面：从 HDF5 导入材料",
        "器件模型与解析版本相同，只替换金材料来源。",
        HDF5_RUN,
        "metasurface_3d_hdf5_result.npz",
    )
    analytic_path = REPO_ROOT / "complex-permittivity-metasurface-3d.ipynb"
    hdf5_path = REPO_ROOT / "complex-permittivity-metasurface-3d-hdf5.ipynb"
    nbformat.write(analytic, analytic_path)
    nbformat.write(hdf5, hdf5_path)
    print("Created:", analytic_path)
    print("Created:", hdf5_path)


if __name__ == "__main__":
    main()
