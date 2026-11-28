"""Create a passive silver multipole file from Hagemann et al. (1975).

The tabulated data are a mid-infrared subset of the public-domain
refractiveindex.info entry ``Ag/nk/Hagemann``.  A single Drude pole is fitted
with the repository's fixed-pole passive fitting utility.  The ``80 nm``
length unit makes the 3.2 um FP-MIM period exactly 40 design cells.
"""

import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.optimize import minimize_scalar


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = str(REPO_ROOT / "src")
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

from fdtdz_jax import PhysicalScale  # noqa: E402
from fdtdz_jax import PermittivityTable  # noqa: E402
from fdtdz_jax import fit_passive_material  # noqa: E402
from fdtdz_jax import read_material  # noqa: E402
from fdtdz_jax import read_material_table  # noqa: E402
from fdtdz_jax.materials import DrudePole  # noqa: E402
from fdtdz_jax.materials import Multipole  # noqa: E402


LENGTH_UNIT_M = 80e-9
DATA_PATH = REPO_ROOT / "examples" / "data" / "silver_hagemann_1975_nk.csv"
MATERIAL_NAME = "silver"
SOURCE = {
    "authors": "H.-J. Hagemann, W. Gudat, and C. Kunz",
    "title": (
        "Optical constants from the far infrared to the x-ray region: "
        "Mg, Al, Cu, Ag, Au, Bi, C, and Al2O3"
    ),
    "journal": "Journal of the Optical Society of America 65, 742-744 (1975)",
    "doi": "10.1364/JOSA.65.000742",
    "database_entry": "Ag/nk/Hagemann (refractiveindex.info)",
    "database_license": "CC0 1.0 public domain dedication",
    "source_wavelength_range_um": [0.4133, 12.4],
    "fit_wavelength_range_um": [2.48, 12.4],
    "target_wavelength_um": 5.63,
}


def _table():
    table = read_material_table(
        DATA_PATH,
        representation="nk",
        axis="wavelength",
        unit="um",
        scale=PhysicalScale(length_unit_m=LENGTH_UNIT_M),
        delimiter=",",
        skiprows=1,
    )
    angular_min = 2 * np.pi * LENGTH_UNIT_M / (SOURCE["fit_wavelength_range_um"][1] * 1e-6)
    angular_max = 2 * np.pi * LENGTH_UNIT_M / (SOURCE["fit_wavelength_range_um"][0] * 1e-6)
    selected = (
        (table.angular_frequencies >= angular_min)
        & (table.angular_frequencies <= angular_max)
    )
    return PermittivityTable(
        table.angular_frequencies[selected],
        table.permittivity[selected],
    )


def _fit_drude_gamma(table):
    def score(gamma):
        fit = fit_passive_material(
            table,
            [DrudePole(1.0, float(gamma))],
            eps_inf=1.0,
        )
        return float(fit.maximum_relative_error)

    coarse = np.geomspace(3e-3, 3e-2, 81)
    best = min((score(value), float(value)) for value in coarse)
    low = max(1e-5, best[1] / 1.5)
    high = best[1] * 1.5
    refinement = minimize_scalar(
        score,
        bounds=(low, high),
        method="bounded",
        options={"xatol": 1e-12},
    )
    gamma = float(refinement.x if refinement.fun <= best[0] else best[1])
    return fit_passive_material(
        table,
        [DrudePole(1.0, gamma)],
        eps_inf=1.0,
    )


def _write_material(path, material):
    if not isinstance(material, Multipole):
        raise TypeError("the fitted silver material must be a Multipole.")
    with h5py.File(path, "w") as archive:
        archive.attrs["schema"] = "fdtdz.materials"
        archive.attrs["schema_version"] = 1
        archive.attrs["units"] = "normalized"
        record = archive.create_group("materials/000000")
        record.attrs["name"] = MATERIAL_NAME
        record.attrs["model"] = "multipole"
        record.create_dataset("eps_inf", data=float(material.eps_inf))
        poles = record.create_group("poles")
        for index, pole in enumerate(material.poles):
            if not isinstance(pole, DrudePole):
                raise TypeError("this generator writes Drude poles only.")
            child = poles.create_group(f"{index:06d}")
            child.attrs["model"] = "drude"
            child.create_dataset(
                "plasma_frequency",
                data=float(pole.plasma_frequency),
            )
            child.create_dataset(
                "collision_frequency",
                data=float(pole.collision_frequency),
            )


def create_silver_material_file(path, report_path=None):
    """Fit and write ``silver_hagemann_1975.h5`` plus an error report."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = _table()
    fit = _fit_drude_gamma(table)
    _write_material(path, fit.material)
    loaded = read_material(path, MATERIAL_NAME)
    if not isinstance(loaded, Multipole) or loaded != fit.material:
        raise RuntimeError("written silver HDF5 did not round-trip.")
    try:
        material_filename = str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        material_filename = str(path)

    target = table.permittivity
    fitted = fit.fitted_permittivity
    real_residual = fitted.real - target.real
    imag_residual = fitted.imag - target.imag
    report = {
        "material_file": material_filename,
        "material": {
            "model": "multipole",
            "eps_inf": _json_float(fit.material.eps_inf),
            "poles": [
                {
                    "model": "drude",
                    "plasma_frequency": _json_float(
                        fit.material.poles[0].plasma_frequency
                    ),
                    "collision_frequency": _json_float(
                        fit.material.poles[0].collision_frequency
                    ),
                }
            ],
        },
        "normalization": {
            "length_unit_m": LENGTH_UNIT_M,
            "units": "normalized",
            "interpolation": "none; analytic ADE evaluation at target samples",
        },
        "source": SOURCE,
        "fit": {
            "method": (
                "existing fit_passive_material with a fixed Drude pole and "
                "eps_inf=1; collision frequency selected by bounded scalar search"
            ),
            "complex_rms_error": _json_float(fit.rms_error),
            "real_rms_error": _json_float(
                np.sqrt(np.mean(real_residual**2))
            ),
            "imaginary_rms_error": _json_float(
                np.sqrt(np.mean(imag_residual**2))
            ),
            "maximum_absolute_error": _json_float(
                fit.maximum_absolute_error
            ),
            "maximum_relative_error": _json_float(
                fit.maximum_relative_error
            ),
        },
        "samples": [
            {
                "wavelength_um": _json_float(
                    LENGTH_UNIT_M * 1e6 * 2 * np.pi / omega
                ),
                "epsilon_real": _json_float(target_value.real),
                "epsilon_imag": _json_float(target_value.imag),
                "fit_real": _json_float(fitted_value.real),
                "fit_imag": _json_float(fitted_value.imag),
            }
            for omega, target_value, fitted_value in zip(
                table.angular_frequencies, target, fitted
            )
        ],
    }
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
    return fit, report


def _json_float(value):
    """Return a JSON-safe Python float."""

    return float(value)


if __name__ == "__main__":
    output_h5 = REPO_ROOT / "examples" / "silver_hagemann_1975.h5"
    output_report = REPO_ROOT / "examples" / "silver_hagemann_1975_fit.json"
    result, details = create_silver_material_file(output_h5, output_report)
    print("Created:", output_h5)
    print("Fit report:", output_report)
    print(
        "Maximum relative error:",
        details["fit"]["maximum_relative_error"],
    )
