"""Run a planar Ag FP-MIM 3D inverse-design capability smoke test."""

import argparse
import json
from pathlib import Path
import time

from planar_ag_mim.runtime import configure_jax_platform
from planar_ag_mim.runtime import has_cuda_device

requested_platform = configure_jax_platform()

import jax
jax.config.update("jax_enable_x64", True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from scipy import ndimage

from fdtdz_jax.inverse_design import binary_flip_local_search
from fdtdz_jax.inverse_design import evaluate_planar_scattering
from fdtdz_jax.inverse_design import minimize_planar_binary_ste
from planar_ag_mim.model import build_planar_ag_mim_setup


REPO_ROOT = Path(__file__).resolve().parents[1]
PATTERN_FILE = REPO_ROOT / "examples" / "planar_ag_mim_patterns_40x40.npz"
REFERENCE_INCIDENT_FIELD_V_PER_M = 1.0
FIELD_Z_START = 6
FIELD_DISPLAY_GAMMA = 0.35


def _connected_components(pattern):
    _, count = ndimage.label(np.asarray(pattern) > 0.5)
    return int(count)


def _edge_fraction(pattern):
    pattern = np.asarray(pattern) > 0.5
    x_edges = np.count_nonzero(pattern != np.roll(pattern, 1, axis=0))
    y_edges = np.count_nonzero(pattern != np.roll(pattern, 1, axis=1))
    return float((x_edges + y_edges) / (2 * pattern.size))


def _target_metrics(setup):
    absorption, reflection, transmission = setup.problem.evaluate_quantities()
    density = setup.problem.evaluate_projected_densities()[0]
    return {
        "absorption": float(absorption),
        "reflection": float(reflection),
        "transmission": float(transmission),
        "fill_fraction": float(density.mean()),
        "edge_fraction": _edge_fraction(density),
    }


def _baseline(patterns, size, num_steps, target_wavelength_m):
    results = {}
    for name, pattern in patterns.items():
        started = time.perf_counter()
        setup = build_planar_ag_mim_setup(
            pattern,
            design_grid_size=(size, size),
            target_wavelength_m=target_wavelength_m,
            num_steps=num_steps,
            dt=0.1,
        )
        objective, gradient = setup.problem(
            need_value=True, need_gradient=True
        )
        metrics = _target_metrics(setup)
        spectrum = evaluate_planar_scattering(setup.problem)
        wavelength_um = 80e-3 / np.maximum(spectrum.frequencies, 1e-12)
        spectrum_mask = (
            np.isfinite(spectrum.absorption)
            & (wavelength_um >= 2.0)
            & (wavelength_um <= 20.0)
        )
        elapsed = time.perf_counter() - started
        power_bounds = (
            0.0 <= metrics["reflection"] <= 1.0
            and 0.0 <= metrics["transmission"] <= 1.0
            and 0.0 <= metrics["absorption"] <= 1.0
            and abs(
                1.0
                - metrics["reflection"]
                - metrics["transmission"]
                - metrics["absorption"]
            )
            < 1e-5
        )
        finite = (
            np.isfinite(objective)
            and np.all(np.isfinite(np.asarray(gradient)))
            and all(np.isfinite(value) for value in metrics.values())
            and np.any(spectrum_mask)
            and power_bounds
        )
        results[name] = {
            "setup": setup,
            "pattern": np.asarray(pattern),
            "objective": float(objective),
            "gradient": np.asarray(gradient),
            "metrics": metrics,
            "spectrum": spectrum,
            "runtime_s": elapsed,
            "finite": bool(finite),
            "components": _connected_components(
                setup.problem.evaluate_projected_densities()[0]
            ),
        }
        print(
            f"{name}: A={metrics['absorption']:.6f}, "
            f"R={metrics['reflection']:.6f}, "
            f"T={metrics['transmission']:.6f}, "
            f"gradient={np.linalg.norm(gradient):.6f}, "
            f"finite={finite}, runtime={elapsed:.2f}s"
        )
    return results


def _plot(
    initial_pattern,
    final_pattern,
    ste_history,
    local_history,
    initial_spectrum,
    final_spectrum,
    electric_field_v_per_m,
    output_path,
):
    figure, axes = plt.subplots(3, 2, figsize=(12, 13.5))
    axes[0, 0].imshow(initial_pattern, origin="lower", cmap="gray_r")
    axes[0, 0].set(
        title="论文初始 Ag 图案",
        xlabel="x 网格",
        ylabel="y 网格",
    )
    axes[0, 1].imshow(final_pattern, origin="lower", cmap="gray_r")
    axes[0, 1].set(
        title="最终严格二值 Ag 图案",
        xlabel="x 网格",
        ylabel="y 网格",
    )

    ste_steps = [record.step for record in ste_history]
    ste_objective = [record.objective_value for record in ste_history]
    flip_steps = [
        len(ste_steps) - 1 + record.iteration for record in local_history
    ]
    flip_objective = [record.objective_value for record in local_history]
    axes[1, 0].plot(ste_steps, ste_objective, "o-", label="STE 真实二值前向")
    axes[1, 0].plot(flip_steps, flip_objective, "s-", label="精确翻转搜索")
    axes[1, 0].set(
        title="目标历史（-A）",
        xlabel="评估次数",
        ylabel="目标值",
    )
    history_axis = axes[1, 0].twinx()
    history_axis.plot(
        [record.step for record in ste_history],
        [record.material_fill_fraction for record in ste_history],
        ":",
        color="tab:green",
        label="Ag 填充率",
    )
    history_axis.plot(
        [record.step for record in ste_history],
        [record.flip_fraction for record in ste_history],
        "x",
        color="black",
        label="像素翻转比例",
    )
    history_axis.set_ylabel("二值变化比例")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    extra_handles, extra_labels = history_axis.get_legend_handles_labels()
    axes[1, 0].legend(
        handles + extra_handles,
        labels + extra_labels,
        fontsize="small",
    )

    wavelength_um = 80e-3 / np.maximum(initial_spectrum.frequencies, 1e-12)
    valid = np.isfinite(initial_spectrum.absorption)
    wavelength_mask = valid & (wavelength_um >= 2.0) & (wavelength_um <= 20.0)
    axes[1, 1].plot(
        wavelength_um[wavelength_mask],
        initial_spectrum.reflection[wavelength_mask],
        label="初始反射率 R",
    )
    axes[1, 1].plot(
        wavelength_um[wavelength_mask],
        initial_spectrum.absorption[wavelength_mask],
        label="初始吸收率 A",
    )
    final_mask = np.isfinite(final_spectrum.absorption)
    final_wavelength = 80e-3 / np.maximum(final_spectrum.frequencies, 1e-12)
    final_mask &= (final_wavelength >= 2.0) & (final_wavelength <= 20.0)
    axes[1, 1].plot(
        final_wavelength[final_mask],
        final_spectrum.absorption[final_mask],
        "--",
        label="最终吸收率 A",
    )
    axes[1, 1].set(
        title="独立复算的 R/A 光谱",
        xlabel="波长（µm）",
        ylabel="功率",
    )
    axes[1, 1].legend()

    electric = electric_field_v_per_m
    x_section = electric.shape[1] // 2
    y_section = electric.shape[2] // 2
    xz = np.linalg.norm(
        electric[:, :, y_section, FIELD_Z_START:],
        axis=0,
    )
    yz = np.linalg.norm(
        electric[:, x_section, :, FIELD_Z_START:],
        axis=0,
    )
    field_max = max(float(np.max(xz)), float(np.max(yz)))
    field_norm = PowerNorm(
        gamma=FIELD_DISPLAY_GAMMA,
        vmin=0.0,
        vmax=field_max,
    )
    nz = electric.shape[-1]
    nx = electric.shape[1]
    ny = electric.shape[2]
    xz_image = axes[2, 0].imshow(
        xz.T,
        origin="lower",
        aspect="auto",
        cmap="YlOrRd",
        norm=field_norm,
        extent=(
            -0.5,
            nx - 0.5,
            FIELD_Z_START - 0.5,
            nz - 0.5,
        ),
    )
    axes[2, 0].set(
        title=(
            f"电场强度 x-z 截面（固定 y 网格 = {y_section}，"
            f"γ={FIELD_DISPLAY_GAMMA:g}）"
        ),
        xlabel="x 网格",
        ylabel="z 网格",
    )
    xz_colorbar = figure.colorbar(xz_image, ax=axes[2, 0])
    xz_colorbar.set_label("电场强度 |E| (V/m)")

    yz_image = axes[2, 1].imshow(
        yz.T,
        origin="lower",
        aspect="auto",
        cmap="YlOrRd",
        norm=field_norm,
        extent=(
            -0.5,
            ny - 0.5,
            FIELD_Z_START - 0.5,
            nz - 0.5,
        ),
    )
    axes[2, 1].set(
        title=(
            f"电场强度 y-z 截面（固定 x 网格 = {x_section}，"
            f"γ={FIELD_DISPLAY_GAMMA:g}）"
        ),
        xlabel="y 网格",
        ylabel="z 网格",
    )
    yz_colorbar = figure.colorbar(yz_image, ax=axes[2, 1])
    yz_colorbar.set_label("电场强度 |E| (V/m)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run(args):
    print("Requested JAX platform:", requested_platform)
    print("JAX backend:", jax.default_backend())
    print("JAX devices:", jax.devices())
    if requested_platform == "cuda" and not has_cuda_device(jax.devices()):
        raise RuntimeError(
            "CUDA was requested but JAX has no CudaDevice. Install a "
            "CUDA-enabled JAX or set FDTDZ_MIM_PLATFORM=cpu."
        )
    run_started = time.perf_counter()
    archive = np.load(PATTERN_FILE)
    pattern_names = (
        "fig8b_bars",
        "fig10a_double_peak",
        "fig11a_double_peak",
    )
    patterns = {
        name: archive[name]
        for name in pattern_names
    }
    flat_baselines = _baseline(
        {"flat_ag_baseline": np.ones((40, 40), dtype=np.uint8)},
        args.design_size,
        args.num_steps,
        args.target_wavelength_um * 1e-6,
    )
    baselines = _baseline(
        patterns,
        args.design_size,
        args.num_steps,
        args.target_wavelength_um * 1e-6,
    )
    stable = {
        name: result
        for name, result in baselines.items()
        if result["finite"]
    }
    if not stable:
        raise RuntimeError("no finite literature-pattern forward result.")
    selected_name = min(
        stable,
        key=lambda name: stable[name]["objective"],
    )
    selected = stable[selected_name]
    print("Selected:", selected_name)
    pattern_metadata = json.loads(str(archive["metadata"]))
    literature_summary = {
        name: {
            "figure": pattern_metadata[name]["figure"],
            "page": pattern_metadata[name]["page"],
            "metrics": result["metrics"],
            "components": result["components"],
            "runtime_s": result["runtime_s"],
            "finite": result["finite"],
        }
        for name, result in baselines.items()
    }

    setup = selected["setup"]
    latent0 = np.asarray(
        setup.design_region.design_parameters.weights,
        dtype=np.float64,
    ).copy()
    ste = minimize_planar_binary_ste(
        setup.problem,
        latent0,
        steps=args.ste_steps,
        learning_rate=args.learning_rate,
        threshold_margin=1e-3,
        tolerance=1e-4,
    )
    local = binary_flip_local_search(
        setup.problem,
        ste.latent,
        iterations=args.flip_iterations,
        candidate_count=latent0.size,
        seed=0,
    )
    final_pattern = local.binary_densities[0].copy()
    for record in local.history:
        density = record.binary_densities[0]
        if not np.all((density == 0) | (density == 1)):
            raise RuntimeError("optimizer history contains non-binary material.")

    fresh = build_planar_ag_mim_setup(
        final_pattern,
        design_grid_size=(args.design_size, args.design_size),
        target_wavelength_m=args.target_wavelength_um * 1e-6,
        num_steps=args.num_steps,
        dt=0.1,
    )
    validation_objective, validation_gradient = fresh.problem(
        need_value=True,
        need_gradient=True,
    )
    validation_metrics = _target_metrics(fresh)
    validation_spectrum = evaluate_planar_scattering(fresh.problem)
    flat_baseline = flat_baselines["flat_ag_baseline"]
    validation_wavelength_um = (
        80e-3 / np.maximum(validation_spectrum.frequencies, 1e-12)
    )
    validation_mask = (
        np.isfinite(validation_spectrum.absorption)
        & (validation_wavelength_um >= 2.0)
        & (validation_wavelength_um <= 20.0)
    )
    field_step = max(1, int(0.55 * args.num_steps))
    fields = fresh.problem.evaluate_field_snapshot(step=field_step)
    reference_incident = np.asarray(fresh.problem.reference_probes[0])
    reference_peak = float(np.max(np.linalg.norm(
        reference_incident,
        axis=1,
    )))
    if reference_peak <= 0.0 or not np.isfinite(reference_peak):
        raise FloatingPointError("reference incident field is not positive.")
    field_scale_v_per_m = (
        REFERENCE_INCIDENT_FIELD_V_PER_M / reference_peak
    )
    electric_field_v_per_m = fields[0] * field_scale_v_per_m
    objective_delta = local.objective_value - selected["objective"]
    replay_error = abs(validation_objective - local.objective_value)
    success = (
        objective_delta < 0.0
        and replay_error <= 1e-5
        and np.all(np.isfinite(validation_gradient))
        and np.any(validation_mask)
    )

    result_path = REPO_ROOT / args.output
    plot_path = result_path.with_suffix(".png")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    ste_density_history = np.stack(
        [record.binary_densities[0] for record in ste.history]
    )
    flip_density_history = np.stack(
        [record.binary_densities[0] for record in local.history]
    )
    np.savez_compressed(
        result_path,
        pattern_names=np.asarray(list(patterns)),
        initial_patterns=np.stack(list(patterns.values())),
        literature_baseline_summary=np.asarray(
            json.dumps(literature_summary, indent=2)
        ),
        flat_ag_objective=flat_baseline["objective"],
        flat_ag_reflection=flat_baseline["metrics"]["reflection"],
        flat_ag_transmission=flat_baseline["metrics"]["transmission"],
        flat_ag_absorption=flat_baseline["metrics"]["absorption"],
        selected_name=np.asarray(selected_name),
        selected_initial_pattern=selected["pattern"],
        initial_objective=selected["objective"],
        initial_reflection=selected["metrics"]["reflection"],
        initial_transmission=selected["metrics"]["transmission"],
        initial_absorption=selected["metrics"]["absorption"],
        initial_fill_fraction=selected["metrics"]["fill_fraction"],
        initial_edge_fraction=selected["metrics"]["edge_fraction"],
        ste_steps=np.asarray([record.step for record in ste.history]),
        ste_objectives=np.asarray(
            [record.objective_value for record in ste.history]
        ),
        ste_flip_fractions=np.asarray(
            [record.flip_fraction for record in ste.history]
        ),
        ste_latent_update_sizes=np.asarray(
            [record.latent_update_size for record in ste.history]
        ),
        ste_fill_fractions=np.asarray(
            [record.material_fill_fraction for record in ste.history]
        ),
        ste_density_history=ste_density_history,
        flip_iterations=np.asarray(
            [record.iteration for record in local.history]
        ),
        flip_objectives=np.asarray(
            [record.objective_value for record in local.history]
        ),
        flip_density_history=flip_density_history,
        accepted_flips=np.asarray(local.accepted_flips, dtype=int),
        final_pattern=final_pattern,
        final_objective=local.objective_value,
        final_reflection=validation_metrics["reflection"],
        final_transmission=validation_metrics["transmission"],
        final_absorption=validation_metrics["absorption"],
        final_fill_fraction=validation_metrics["fill_fraction"],
        final_edge_fraction=validation_metrics["edge_fraction"],
        independent_objective=validation_objective,
        replay_error=replay_error,
        target_wavelength_m=args.target_wavelength_um * 1e-6,
        target_frequency=fresh.target_frequency,
        frequencies=validation_spectrum.frequencies,
        initial_reflection_spectrum=selected["spectrum"].reflection,
        initial_transmission_spectrum=selected["spectrum"].transmission,
        initial_absorption_spectrum=selected["spectrum"].absorption,
        final_reflection_spectrum=validation_spectrum.reflection,
        final_transmission_spectrum=validation_spectrum.transmission,
        final_absorption_spectrum=validation_spectrum.absorption,
        electric_snapshot=fields[0],
        electric_snapshot_v_per_m=electric_field_v_per_m,
        reference_incident_field_peak_normalized=reference_peak,
        reference_incident_field_peak_v_per_m=(
            REFERENCE_INCIDENT_FIELD_V_PER_M
        ),
        electric_field_scale_v_per_m=field_scale_v_per_m,
        field_display_gamma=FIELD_DISPLAY_GAMMA,
        field_z_start=FIELD_Z_START,
        magnetic_snapshot=fields[1],
        displacement_snapshot=fields[2],
        field_step=np.asarray(field_step),
        success=np.asarray(success),
    )
    _plot(
        selected["pattern"],
        final_pattern,
        ste.history,
        local.history,
        selected["spectrum"],
        validation_spectrum,
        electric_field_v_per_m,
        plot_path,
    )
    summary = {
        "success": bool(success),
        "selected_pattern": selected_name,
        "design_grid": [args.design_size, args.design_size],
        "target_wavelength_m": args.target_wavelength_um * 1e-6,
        "initial_objective": float(selected["objective"]),
        "final_objective": float(local.objective_value),
        "objective_delta": float(objective_delta),
        "independent_objective": float(validation_objective),
        "replay_error": float(replay_error),
        "initial_metrics": selected["metrics"],
        "final_metrics": validation_metrics,
        "flat_ag_metrics": flat_baseline["metrics"],
        "literature_baselines": literature_summary,
        "ste_steps": int(args.ste_steps),
        "accepted_flips": [int(value) for value in local.accepted_flips],
        "device": str(jax.devices()[0]),
        "runtime_s": float(time.perf_counter() - run_started),
        "limitations": (
            "Capability smoke test only; the coarse grid and short run do not "
            "reproduce the paper's absorption performance."
        ),
    }
    result_path.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0 if success else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design-size", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=800)
    parser.add_argument("--ste-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--flip-iterations", type=int, default=3)
    parser.add_argument("--target-wavelength-um", type=float, default=5.63)
    parser.add_argument(
        "--output",
        default="inverse_design_planar_ag_mim_3d.npz",
    )
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
