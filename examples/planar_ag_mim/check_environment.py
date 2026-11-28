"""Verify that the selected CUDA or CPU JAX backend is ready for the MIM run."""

from pathlib import Path
import sys


EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXAMPLES_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from examples.planar_ag_mim.runtime import configure_jax_platform
from examples.planar_ag_mim.runtime import has_cuda_device

requested = configure_jax_platform()

import jax
from matplotlib import font_manager

devices = jax.devices()
backend = jax.default_backend()
print("Requested platform:", requested)
print("JAX backend:", backend)
print("JAX devices:", devices)

if requested == "cuda" and not has_cuda_device(devices):
    windows_hint = ""
    if sys.platform == "win32":
        windows_hint = (
            " Native Windows does not provide the JAX CUDA wheel used by this "
            "project. Run the notebook in the CUDA-enabled WSL2 kernel "
            "instead of the Windows Anaconda kernel."
        )
    raise RuntimeError(
        "CUDA was requested but JAX has no CudaDevice. Install a CUDA-enabled "
        "JAX in this environment, for example with "
        'FDTDZ_BUILD_CUDA=0 python -m pip install -e ".[cuda12]", then '
        "restart the kernel." + windows_hint
    )

if backend == "cuda":
    probe = jax.jit(lambda value: value + 1)(jax.numpy.ones((4,)))
    probe.block_until_ready()
    print("GPU probe device:", probe.device)


cjk_names = {
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
}
available_fonts = {
    font.name for font in font_manager.fontManager.ttflist
}
matching_fonts = sorted(cjk_names & available_fonts)
if matching_fonts:
    print("CJK font:", matching_fonts[0])
else:
    hint = "sudo apt update && sudo apt install fonts-noto-cjk"
    raise RuntimeError(
        "No supported CJK font was found by Matplotlib. "
        f"On Ubuntu/WSL run: {hint}; then remove "
        "~/.cache/matplotlib and restart the kernel."
    )

print("MIM JAX environment check passed.")
