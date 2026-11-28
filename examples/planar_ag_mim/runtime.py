"""Runtime environment selection for the planar Ag FP-MIM example."""

import os


def configure_jax_platform(default="cuda"):
    """Select the JAX platform before ``jax`` is imported.

    ``FDTDZ_MIM_PLATFORM`` takes precedence, followed by an existing
    ``JAX_PLATFORMS`` value, then ``default``. Call this function from a new
    process or immediately after restarting the notebook kernel.
    """

    requested = (
        os.environ.get("FDTDZ_MIM_PLATFORM")
        or os.environ.get("JAX_PLATFORMS")
        or default
    )
    requested = requested.strip().lower()
    if requested == "auto":
        os.environ.pop("JAX_PLATFORMS", None)
    else:
        os.environ["JAX_PLATFORMS"] = "cuda" if requested == "gpu" else requested
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    return requested


def has_cuda_device(devices):
    """Return whether the device collection contains an NVIDIA CUDA device."""

    for device in devices:
        text = f"{type(device).__name__} {device}".lower()
        if "cuda" in text or "nvidia" in text:
            return True
    return False


__all__ = ["configure_jax_platform", "has_cuda_device"]
