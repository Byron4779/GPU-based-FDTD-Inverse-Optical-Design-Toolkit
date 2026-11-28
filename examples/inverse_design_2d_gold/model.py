"""Model utilities specific to the gold-air wire-grid example."""

import numpy as np


def sparse_random_design(
    grid_size,
    target_fraction=0.3,
    seed=0,
    dtype=np.float64,
):
    """Return a Bernoulli material/background seed for this example only."""

    nx, ny = (int(value) for value in grid_size)
    target_fraction = float(target_fraction)
    if nx < 1 or ny < 1:
        raise ValueError("grid_size entries must be positive.")
    if not 0.0 < target_fraction < 1.0:
        raise ValueError(
            "target_fraction must be strictly between zero and one."
        )
    rng = np.random.default_rng(int(seed))
    return (rng.random((nx, ny)) < target_fraction).astype(dtype)


__all__ = ["sparse_random_design"]
