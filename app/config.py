"""Settings for the app.

Every setting has a sensible default and can be changed with an environment variable.
"""

import os
import sys
from pathlib import Path

# The project folder (the folder that contains app/).
PROJECT_DIR = Path(__file__).resolve().parent.parent


def _register_cuda_dlls() -> None:
    """On Windows, tell Python where the pip-installed CUDA libraries live.

    The packages in requirements-gpu.txt put their DLL files in
    site-packages/nvidia/<name>/bin. Windows does not look there by itself,
    so we add those folders to the DLL search path. On other systems, or when
    the GPU packages are not installed, this does nothing.
    """
    if sys.platform != "win32":
        return
    for site_dir in sys.path:
        nvidia_dir = Path(site_dir) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            # Some libraries load their helpers through PATH instead.
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _gpu_available() -> bool:
    """Return True if CTranslate2 can see an NVIDIA GPU."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def load_settings() -> dict:
    """Work out all settings from the environment and the hardware."""
    _register_cuda_dlls()

    device = os.environ.get("DEVICE") or ("cuda" if _gpu_available() else "cpu")
    on_gpu = device == "cuda"

    models_dir = Path(os.environ.get("MODELS_DIR") or PROJECT_DIR / "models")

    return {
        "models_dir": models_dir,
        "translation_model_dir": Path(
            os.environ.get("TRANSLATION_MODEL_DIR") or models_dir / "opus-mt-sv-en-ct2"
        ),
        "device": device,
        "compute_type": os.environ.get("COMPUTE_TYPE") or ("float16" if on_gpu else "int8"),
        "whisper_size": os.environ.get("WHISPER_SIZE") or ("medium" if on_gpu else "small"),
    }
