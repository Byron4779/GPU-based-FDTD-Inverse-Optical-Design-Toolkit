"""Build the planar Ag FP-MIM smoke-test notebook."""

from pathlib import Path

import nbformat


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "inverse_design_planar_ag_mim_3d.ipynb"


CELLS = [
    (
        "markdown",
        """# 平面图案逆设计

本 notebook 用于验证 **完整软件流程**：把二维 Ag 二值图案沿固定厚度层
投影到三维全矢量 FDTD 模型中，再进行单频目标优化。

这里关注的是求解器、梯度、优化和复算流程是否正确。默认配置只做快速能力
验证，不宣称复现论文中的器件性能。原有二维 TMz 逆设计 notebook 不受影响。""",
    ),
    (
        "markdown",
        """## 运行平台

本示例默认请求 CUDA。JAX 的 CUDA wheel 应安装在 Linux/WSL2 环境；原生
Windows Anaconda kernel 即使能看到 NVIDIA 显卡，也不能通过 `jax[cuda12]`
获得 CUDA 后端。请使用已经运行成功的 WSL2 GPU kernel。在 WSL 项目目录中：

```bash
export FDTDZ_BUILD_CUDA=0
python -m pip install -e ".[cuda12]"
python examples/planar_ag_mim/check_environment.py
```

原生 Windows 环境应切换到 CPU；在启动 Jupyter 或重启 kernel 前设置：

```powershell
$env:FDTDZ_MIM_PLATFORM = "cpu"
```

切回 GPU：

```powershell
$env:FDTDZ_MIM_PLATFORM = "cuda"
```

JAX 平台只能在导入前选择，修改后必须重启 kernel。示例不会在请求 CUDA 后
静默回退到 CPU。

如果图里的中文显示为方框，WSL 需要一次性安装中文字体：

```bash
sudo apt update
sudo apt install fonts-noto-cjk
rm -rf ~/.cache/matplotlib
```

然后重启 Jupyter kernel。`check_environment.py` 也会检查 Matplotlib 是否能
找到可用的中文（CJK）字体。""",
    ),
    (
        "markdown",
        """## 1. 坐标约定与 FP-MIM 几何

`rho[x, y]` 是 x-y 平面内的二维设计变量，x 和 y 方向均周期。正 z 方向是
光传播方向，材料叠层依次为：

```text
入射侧空气 → 反射监视面 → 图案化 Ag → SiO2 → Ag 背反射层
→ 透射监视面 / 基底
```

设计层位于两端 z-CPML 之间。SiO2 间隔层和 Ag 背反射层都是固定材料区域，
不参与图案优化。""",
    ),
    (
        "code",
        """import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from examples.planar_ag_mim.runtime import configure_jax_platform
from examples.planar_ag_mim.runtime import has_cuda_device

requested_platform = configure_jax_platform()

import jax
jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import numpy as np

from fdtdz_jax import read_material
from fdtdz_jax.inverse_design import binary_flip_local_search
from fdtdz_jax.inverse_design import minimize_planar_binary_ste
from examples.planar_ag_mim.model import build_planar_ag_mim_setup

DESIGN_SIZE = int(os.environ.get("PLANAR_DESIGN_SIZE", "8"))
NUM_STEPS = int(os.environ.get("PLANAR_NUM_STEPS", "800"))
TARGET_WAVELENGTH_UM = float(
    os.environ.get("PLANAR_TARGET_WAVELENGTH_UM", "5.63")
)
print("设计网格：", DESIGN_SIZE, "×", DESIGN_SIZE)
print("时间步数：", NUM_STEPS)
print("请求的平台：", requested_platform)
print("JAX 后端：", jax.default_backend())
print("JAX 设备：", jax.devices())
if requested_platform == "cuda" and not has_cuda_device(jax.devices()):
    raise RuntimeError(
        "请求了 CUDA，但 JAX 设备中没有 CudaDevice。请安装 CUDA JAX，"
        "或设置 FDTDZ_MIM_PLATFORM=cpu 后重启 kernel。"
    )""",
    ),
    (
        "markdown",
        """## 2. Ag 材料文件与参数检查

Johnson–Christy 银数据不覆盖论文所需的中红外波段。因此本示例采用
Hagemann 等人（1975）的数据，并使用 refractiveindex.info 发布的 CC0
公共领域版本。""",
    ),
    (
        "code",
        """material_path = ROOT / "examples" / "silver_hagemann_1975.h5"
silver = read_material(material_path, "silver")
fit_report = json.loads(
    (ROOT / "examples" / "silver_hagemann_1975_fit.json").read_text(
        encoding="utf-8"
    )
)

omega_target = 2 * np.pi * 80e-9 / (TARGET_WAVELENGTH_UM * 1e-6)
epsilon_target = silver.relative_permittivity(
    np.asarray([omega_target])
)[0]
print("材料模型：", type(silver).__name__)
print("背景相对介电常数：", silver.eps_inf)
print("色散极点数量：", len(silver.poles))
print("目标波长处的相对介电常数：", epsilon_target)
print(
    "最大相对拟合误差：",
    fit_report["fit"]["maximum_relative_error"],
)""",
    ),
    (
        "markdown",
        """## 3. 从论文提取的二值初始结构

本示例实际优化的初始结构来自论文 **图 11(a)**。图像中黑色区域表示 Ag，
白色区域表示空气。这里只使用论文的几何和响应数据，不使用扩散模型流程。

![论文图 11(a) 的二值结构](examples/planar_ag_mim_fig11a_pattern.png)""",
    ),
    (
        "markdown",
        """## 4. 光源、CPML、监视面与固定基底

默认使用 8×8 的小网格快速验证流程，但仍保持论文中的 3.2 µm 周期，因此
每个横向网格对应 400 nm。若需要更高分辨率，可设置：

```powershell
$env:PLANAR_DESIGN_SIZE = "40"
$env:PLANAR_NUM_STEPS = "2400"
```

快速模式会把论文的 40×40 图案重采样到 8×8。这一步只是分辨率转换，
不是优化造成的形状变化；因此下面不再重复绘制尚未优化的 8×8 图案。""",
    ),
    (
        "code",
        """selected_name = "fig11a_double_peak"
selected_label = "图 11(a) 双峰结构"
initial_pattern_40 = np.load(
    ROOT / "examples" / "planar_ag_mim_patterns_40x40.npz"
)[selected_name]
setup = build_planar_ag_mim_setup(
    initial_pattern_40,
    design_grid_size=(DESIGN_SIZE, DESIGN_SIZE),
    target_wavelength_m=TARGET_WAVELENGTH_UM * 1e-6,
    num_steps=NUM_STEPS,
    dt=0.1,
)
problem = setup.problem

print("当前选用的论文结构：", selected_label)
print("材料网格形状：", setup.material_ids.shape)
print(
    "设计区域 x 范围：",
    setup.design_region.x0,
    "到",
    setup.design_region.x1,
)
print(
    "设计区域 y 范围：",
    setup.design_region.y0,
    "到",
    setup.design_region.y1,
)
print("光源所在 z：", problem.source.electric_z_index)
print("反射监视面 z：", problem.reflection_probe_z)
print("设计层 z 范围：", setup.design_region.z0, "到", setup.design_region.z1)
print("透射监视面 z：", problem.transmission_probe_z)
print(
    "固定 SiO2/Ag 背层材料编号：",
    np.unique(setup.material_ids[:, :, 12:18]),
)""",
    ),
    (
        "code",
        """initial_density = problem.evaluate_projected_densities()[0]
print("实际进入 FDTD 的密度取值：", np.unique(initial_density))""",
    ),
    (
        "markdown",
        """## 5. 可微的反射率与吸收率目标

损失函数直接在 JAX 中计算器件与空单元参考监视信号的 DFT 幅值。NumPy
衍射分析只在优化结束后用于独立检查，不进入反向传播。""",
    ),
    (
        "code",
        """value, gradient = problem(need_value=True, need_gradient=True)
absorption, reflection, transmission = problem.evaluate_quantities()
print("目标值（-A）：", value)
print("吸收率 A：", absorption)
print("反射率 R：", reflection)
print("透射率 T：", transmission)
print("梯度范数：", float(np.linalg.norm(gradient)))
assert np.isfinite(value)
assert np.all(np.isfinite(np.asarray(gradient)))""",
    ),
    (
        "markdown",
        """## 6. 二值 STE 与精确二值翻转搜索

每次真实前向都只使用 0 或 1。连续隐变量仅作为优化器提出的候选变量，
不会直接进入 FDTD。局部搜索会重新计算每个候选的精确二值材料。""",
    ),
    (
        "code",
        """latent0 = np.asarray(
    setup.design_region.design_parameters.weights,
    dtype=np.float64,
).copy()

ste = minimize_planar_binary_ste(
    problem,
    latent0,
    steps=1,
    learning_rate=0.5,
    threshold_margin=1e-3,
)
local = binary_flip_local_search(
    problem,
    ste.latent,
    iterations=1,
    candidate_count=min(32, latent0.size),
    seed=0,
)
final_pattern = local.binary_densities[0]

print("STE 评估次数：", len(ste.history))
print(
    "STE 目标历史：",
    [record.objective_value for record in ste.history],
)
print("局部搜索接受的翻转位置：", local.accepted_flips)
print("局部搜索后的目标值：", local.objective_value)
print("最终材料密度取值：", np.unique(final_pattern))""",
    ),
    (
        "markdown",
        """## 7. 独立二值前向复算

根据最终 0/1 图案重新构建一个全新问题，不复用优化器状态或时间推进历史。
若两次目标值一致，说明最终结果不是优化器内部状态造成的假象。""",
    ),
    (
        "code",
        """fresh = build_planar_ag_mim_setup(
    final_pattern,
    design_grid_size=(DESIGN_SIZE, DESIGN_SIZE),
    target_wavelength_m=TARGET_WAVELENGTH_UM * 1e-6,
    num_steps=NUM_STEPS,
    dt=0.1,
)
independent_value, independent_gradient = fresh.problem(
    need_value=True,
    need_gradient=True,
)
print("优化器报告的目标值：", local.objective_value)
print("独立重建后的目标值：", independent_value)
print(
    "两者差值：",
    abs(float(independent_value - local.objective_value)),
)
assert np.all(np.isfinite(np.asarray(independent_gradient)))""",
    ),
    (
        "markdown",
        """## 8. 目标历史、光谱与场截面

本 notebook 当前使用 800 步快速配置。下面读取已保存的完整能力验证结果，
用较短时间展示目标历史、光谱以及 x-z、y-z 场截面。

底部两张场图分别取：

- x-z 截面：固定 `y = ny // 2`；
- y-z 截面：固定 `x = nx // 2`。

图中移除了 `z = 0–5` 的波源区域，只显示 `z ≥ 6` 的反射监视面、
设计层、间隔层、背反射层和出射侧。颜色表示电场强度 `|E|`，单位为
`V/m`，右侧色条给出对应数值。

当前求解器的源没有绝对的激光功率标定，因此这里规定空单元反射监视面上的
入射场峰值为 `1 V/m`；其他位置的场幅值均由这个参考值换算。若实际入射场为
其他数值，所有场幅值可按比例缩放。

为了让金属层后的弱场也可见，颜色采用 `γ = 0.35` 的非线性亮度映射。色条
数值仍是物理的 `V/m`。""",
    ),
    (
        "code",
        """saved_result = np.load(
    ROOT / "inverse_design_planar_ag_mim_3d.npz"
)
print("保存结果是否通过：", bool(saved_result["success"]))
print("初始目标值：", saved_result["initial_objective"])
print("最终目标值：", saved_result["final_objective"])
print("独立复算误差：", saved_result["replay_error"])
print(
    "场图参考入射峰值（V/m）：",
    saved_result["reference_incident_field_peak_v_per_m"],
)
print("场图 z 起点：", saved_result["field_z_start"])

figure, axis = plt.subplots(figsize=(12, 13.5))
axis.imshow(plt.imread(
    ROOT / "inverse_design_planar_ag_mim_3d.png"
))
axis.axis("off")
figure.tight_layout()""",
    ),
    (
        "code",
        """figure, axis = plt.subplots(figsize=(8, 4))
axis.plot(
    saved_result["ste_steps"],
    saved_result["ste_objectives"],
    "o-",
    label="STE 真实二值前向",
)
axis.plot(
    len(saved_result["ste_steps"]) - 1
    + saved_result["flip_iterations"],
    saved_result["flip_objectives"],
    "s-",
    label="精确翻转状态",
)
axis.set(
    title="已保存能力验证结果的目标历史",
    xlabel="评估次数",
    ylabel="-A",
)
axis.legend()
figure.tight_layout()""",
    ),
    (
        "markdown",
        """## 9. 限制与复现方法

- 默认网格较粗，不能用于复现论文光谱。
- 优化器只处理一个目标频率。
- 当前没有相位、连续性、最小特征尺寸或严格体积约束。
- 精确翻转搜索可能过拟合短时仿真，并提高 Ag 填充率。
- 已记录结果来自 CPU；GPU 运行时间需要单独测量。

完整运行命令：

```powershell
$env:PYTHONPATH = "src"
$env:JAX_PLATFORMS = "cpu"
python examples/planar_ag_mim_3d.py
```

更长的高分辨率运行：

```powershell
python examples/planar_ag_mim_3d.py `
  --design-size 40 `
  --num-steps 2400 `
  --ste-steps 10 `
  --learning-rate 0.1
```""",
    ),
]


def build():
    notebook = nbformat.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    for cell_type, source in CELLS:
        if cell_type == "markdown":
            notebook.cells.append(nbformat.v4.new_markdown_cell(source))
        else:
            notebook.cells.append(nbformat.v4.new_code_cell(source))
    nbformat.write(notebook, NOTEBOOK)
    return NOTEBOOK


if __name__ == "__main__":
    print(build())
