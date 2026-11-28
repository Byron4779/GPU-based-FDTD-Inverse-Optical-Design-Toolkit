"""Evaluate a paper pattern directly on the original 40 x 40 grid."""

import argparse
import json
from pathlib import Path
import time

from planar_ag_mim.runtime import configure_jax_platform
from planar_ag_mim.runtime import has_cuda_device

requested_platform = configure_jax_platform()

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

from fdtdz_jax.inverse_design import evaluate_planar_scattering
from planar_ag_mim.model import build_planar_ag_mim_setup


REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="fig11a_double_peak")
    parser.add_argument("--num-steps", type=int, default=800)
    parser.add_argument(
        "--output",
        default="inverse_design_planar_ag_mim_40grid_reference.npz",
    )
    args = parser.parse_args()
    print("Requested JAX platform:", requested_platform)
    print("JAX backend:", jax.default_backend())
    if requested_platform == "cuda" and not has_cuda_device(jax.devices()):
        raise RuntimeError(
            "CUDA was requested but JAX has no CudaDevice. Install CUDA JAX "
            "or set FDTDZ_MIM_PLATFORM=cpu."
        )

    archive = np.load(
        REPO_ROOT / "examples" / "planar_ag_mim_patterns_40x40.npz"
    )
    pattern = archive[args.pattern]
    if pattern.shape != (40, 40):
        raise ValueError("the selected pattern is not on the original grid.")

    started = time.perf_counter()
    setup = build_planar_ag_mim_setup(
        pattern,
        design_grid_size=(40, 40),
        target_wavelength_m=5.63e-6,
        num_steps=args.num_steps,
        dt=0.1,
    )
    objective = float(setup.problem(need_value=True, need_gradient=False)[0])
    absorption, reflection, transmission = (
        float(value) for value in setup.problem.evaluate_quantities()
    )
    spectrum = evaluate_planar_scattering(setup.problem)
    wavelength_um = 80e-3 / np.maximum(spectrum.frequencies, 1e-12)
    valid = (
        np.isfinite(spectrum.absorption)
        & (wavelength_um >= 2.0)
        & (wavelength_um <= 20.0)
    )
    success = (
        np.isfinite(objective)
        and np.any(valid)
        and 0.0 <= absorption <= 1.0
        and 0.0 <= reflection <= 1.0
        and 0.0 <= transmission <= 1.0
    )
    output = REPO_ROOT / args.output
    np.savez_compressed(
        output,
        pattern_name=np.asarray(args.pattern),
        pattern=pattern,
        design_grid=np.asarray([40, 40]),
        objective=np.asarray(objective),
        absorption=np.asarray(absorption),
        reflection=np.asarray(reflection),
        transmission=np.asarray(transmission),
        fill_fraction=np.asarray(pattern.mean()),
        target_wavelength_m=np.asarray(5.63e-6),
        frequencies=spectrum.frequencies,
        reflection_spectrum=spectrum.reflection,
        transmission_spectrum=spectrum.transmission,
        absorption_spectrum=spectrum.absorption,
        success=np.asarray(success),
    )
    summary = {
        "success": bool(success),
        "pattern": args.pattern,
        "pattern_shape": list(pattern.shape),
        "objective": objective,
        "absorption": absorption,
        "reflection": reflection,
        "transmission": transmission,
        "fill_fraction": float(pattern.mean()),
        "device": str(jax.devices()[0]),
        "runtime_s": time.perf_counter() - started,
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if success else 2)


if __name__ == "__main__":
    main()
