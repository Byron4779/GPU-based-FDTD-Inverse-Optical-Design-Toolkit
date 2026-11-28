"""Shared validation and Yee-coordinate helpers for 3D high-level APIs."""

import math

import numpy as np


YEE_OFFSETS = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))


def positive_finite(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number.")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero.")
    return value


def real_tuple(name, value, length, positive=False):
    try:
        values = tuple(value)
    except TypeError as error:
        raise TypeError(f"{name} must contain {length} real values.") from error
    if len(values) != length:
        raise ValueError(f"{name} must contain {length} values.")
    result = []
    for item in values:
        if isinstance(item, (bool, np.bool_)) or not isinstance(
            item, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} must contain real values.")
        item = float(item)
        if not math.isfinite(item) or (positive and item <= 0.0):
            qualifier = "finite positive" if positive else "finite"
            raise ValueError(f"{name} must contain {qualifier} values.")
        result.append(item)
    return tuple(result)


def material_name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("material must be a non-empty material name.")
    return value.strip()


def yee_coordinates(grid, component):
    offsets = YEE_OFFSETS[component]
    return tuple(
        (np.arange(count, dtype=float) + offset) * spacing
        for count, spacing, offset in zip(
            grid.shape, grid.spacing, offsets
        )
    )


__all__ = [
    "YEE_OFFSETS",
    "material_name",
    "positive_finite",
    "real_tuple",
    "yee_coordinates",
]
