"""Validation metrics for continuous and endpoint-material designs."""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class TransmissionMetrics:
    amplitude: float
    transmittance: float
    phase_degrees: float
    phase_error_degrees: float
    phase_residual: float
    amplitude_ok: bool
    power_ok: bool


@dataclass(frozen=True)
class DensityMetrics:
    material_fraction: float
    gray_fraction: float
    effective_area: float
    effective_width: float
    effective_thickness: float
    aspect_ratio: float

    @property
    def metal_fraction(self):
        """Backward-compatible alias for ``material_fraction``."""

        return self.material_fraction


@dataclass(frozen=True)
class BinaryTopologyMetrics:
    material_fraction: float
    background_fraction: float
    minimum_material_feature: int
    minimum_background_feature: int
    material_components: int
    background_components: int

    @property
    def metal_fraction(self):
        return self.material_fraction

    @property
    def air_fraction(self):
        return self.background_fraction

    @property
    def minimum_metal_feature(self):
        return self.minimum_material_feature

    @property
    def minimum_air_feature(self):
        return self.minimum_background_feature

    @property
    def metal_components(self):
        return self.material_components

    @property
    def air_components(self):
        return self.background_components


def transmission_metrics(
    coefficient,
    *,
    target_phase_degrees: float,
    amplitude_floor: float = 1e-4,
) -> TransmissionMetrics:
    """Report phase and power without hiding failed binary endpoints."""

    coefficient = complex(np.asarray(coefficient))
    amplitude = abs(coefficient)
    transmittance = amplitude**2
    phase = float(np.degrees(np.angle(coefficient)))
    phase_error = abs(
        float(
            np.degrees(
                np.angle(
                    np.exp(
                        1j
                        * (
                            np.radians(phase)
                            - np.radians(float(target_phase_degrees))
                        )
                    )
                )
            )
        )
    )
    residual = (
        math.inf
        if amplitude == 0.0
        else abs(1.0 + coefficient.real / amplitude)
    )
    return TransmissionMetrics(
        amplitude=amplitude,
        transmittance=transmittance,
        phase_degrees=phase,
        phase_error_degrees=phase_error,
        phase_residual=residual,
        amplitude_ok=amplitude >= float(amplitude_floor),
        power_ok=0.0 <= transmittance <= 1.0,
    )


def density_metrics(
    rho_projected,
    gray_bounds=(0.1, 0.9),
) -> DensityMetrics:
    """Compute volume, effective dimensions, and gray-fraction metrics."""

    density = np.asarray(rho_projected, dtype=np.float64)
    if density.ndim != 2:
        raise ValueError("rho_projected must be a two-dimensional array.")
    low, high = (float(value) for value in gray_bounds)
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("gray_bounds must satisfy 0 <= low < high <= 1.")
    width = float(np.sum(np.mean(density, axis=1)))
    thickness = float(np.sum(np.mean(density, axis=0)))
    return DensityMetrics(
        material_fraction=float(np.mean(density)),
        gray_fraction=float(np.mean((density > low) & (density < high))),
        effective_area=float(np.sum(density)),
        effective_width=width,
        effective_thickness=thickness,
        aspect_ratio=width / max(thickness, 1e-12),
    )


def _periodic_axes(value):
    axes = tuple(sorted(set(int(axis) for axis in value)))
    if any(axis not in (0, 1) for axis in axes):
        raise ValueError("periodic_axes entries must be 0 or 1.")
    return axes


def _component_count(mask, periodic_axes=(0,)):
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0
    periodic_axes = _periodic_axes(periodic_axes)
    padded = mask
    for axis in range(2):
        pad_width = ((1, 1), (0, 0)) if axis == 0 else ((0, 0), (1, 1))
        padded = np.pad(
            padded,
            pad_width,
            mode="wrap" if axis in periodic_axes else "edge",
        )
    labels, _ = ndimage.label(padded)
    center = labels[1:-1, 1:-1]
    return int(np.unique(center[center > 0]).size)


def _largest_opening_scale(mask, periodic_axes=(0,)):
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0
    limit = min(mask.shape)
    periodic_axes = _periodic_axes(periodic_axes)
    for scale in range(limit, 0, -1):
        structure = np.ones((scale, scale), dtype=bool)
        padded = mask
        for axis in range(2):
            pad_width = (
                ((scale, scale), (0, 0))
                if axis == 0
                else ((0, 0), (scale, scale))
            )
            padded = np.pad(
                padded,
                pad_width,
                mode="wrap" if axis in periodic_axes else "edge",
            )
        opened = ndimage.binary_opening(padded, structure=structure)
        opened = opened[scale:-scale, scale:-scale]
        if np.array_equal(opened, mask):
            return int(scale)
    return 1


def binary_topology_metrics(
    rho_binary,
    material_threshold: float = 0.5,
    periodic_axes=(0,),
) -> BinaryTopologyMetrics:
    """Approximate minimum square feature size and periodic-x connectivity."""

    density = np.asarray(rho_binary, dtype=np.float64)
    if density.ndim != 2:
        raise ValueError("rho_binary must be a two-dimensional array.")
    if not np.all(np.isin(density, (0.0, 1.0))):
        raise ValueError("rho_binary must contain only endpoint values 0 and 1.")
    material = density >= float(material_threshold)
    background = ~material
    return BinaryTopologyMetrics(
        material_fraction=float(np.mean(material)),
        background_fraction=float(np.mean(background)),
        minimum_material_feature=_largest_opening_scale(
            material, periodic_axes
        ),
        minimum_background_feature=_largest_opening_scale(
            background, periodic_axes
        ),
        material_components=_component_count(material, periodic_axes),
        background_components=_component_count(background, periodic_axes),
    )


def phase_error_degrees(
    coefficient,
    target_phase_degrees: float,
) -> float:
    """Return the smallest wrapped phase error in degrees."""

    return transmission_metrics(
        coefficient,
        target_phase_degrees=target_phase_degrees,
    ).phase_error_degrees


__all__ = [
    "BinaryTopologyMetrics",
    "DensityMetrics",
    "TransmissionMetrics",
    "binary_topology_metrics",
    "density_metrics",
    "phase_error_degrees",
    "transmission_metrics",
]
