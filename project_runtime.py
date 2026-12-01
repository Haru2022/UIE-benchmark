"""Shared, account-independent runtime paths for the benchmark applications."""

import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RUNTIME_ROOT = os.path.join(PROJECT_ROOT, "runtime")
ENV_ROOT = os.path.abspath(os.path.expanduser(
    os.environ.get("UIE_ENV_ROOT") or os.path.join(RUNTIME_ROOT, "conda", "envs")))
CACHE_ROOT = os.path.abspath(os.path.expanduser(
    os.environ.get("UIE_CACHE_ROOT") or os.path.join(RUNTIME_ROOT, "cache")))
TMP_ROOT = os.path.abspath(os.path.expanduser(
    os.environ.get("UIE_TMP_DIR") or os.path.join(RUNTIME_ROOT, "tmp")))
ANNOTATIONS_ROOT = os.path.join(CACHE_ROOT, "annotations")


def configure_runtime():
    """Keep generated files in the project, while honoring explicit overrides."""
    # Gradio checks its own HTTP startup endpoint. Local requests must bypass
    # the host's external HTTP/HTTPS proxies.
    for key in ("NO_PROXY", "no_proxy"):
        bypass = {value.strip() for value in os.environ.get(key, "").split(",") if value.strip()}
        os.environ[key] = ",".join(sorted(bypass | {"localhost", "127.0.0.1", "0.0.0.0"}))
    defaults = {
        "UIE_ENV_ROOT": ENV_ROOT,
        "UIE_CACHE_ROOT": CACHE_ROOT,
        "UIE_TMP_DIR": TMP_ROOT,
        "TORCH_HOME": os.path.join(CACHE_ROOT, "torch"),
        "HF_HOME": os.path.join(CACHE_ROOT, "huggingface"),
        "PIP_CACHE_DIR": os.path.join(CACHE_ROOT, "pip"),
        "GRADIO_TEMP_DIR": os.path.join(CACHE_ROOT, "gradio"),
        "XDG_CACHE_HOME": CACHE_ROOT,
        "MPLCONFIGDIR": os.path.join(CACHE_ROOT, "matplotlib"),
        "NUMBA_CACHE_DIR": os.path.join(CACHE_ROOT, "numba"),
        "TRITON_CACHE_DIR": os.path.join(CACHE_ROOT, "triton"),
        "TORCH_EXTENSIONS_DIR": os.path.join(CACHE_ROOT, "torch_extensions"),
        "CUDA_CACHE_PATH": os.path.join(CACHE_ROOT, "cuda"),
        "TMPDIR": TMP_ROOT,
        "TMP": TMP_ROOT,
        "TEMP": TMP_ROOT,
        "GRADIO_ANALYTICS_ENABLED": "False",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        os.environ.setdefault(key, os.path.join(os.environ["HF_HOME"], "hub"))
    os.environ.setdefault("HF_ASSETS_CACHE", os.path.join(os.environ["HF_HOME"], "assets"))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    directories = [ANNOTATIONS_ROOT, TMP_ROOT]
    directories.extend(os.environ[key] for key in (
        "TORCH_HOME", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
        "HF_ASSETS_CACHE", "PIP_CACHE_DIR", "GRADIO_TEMP_DIR", "XDG_CACHE_HOME",
        "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "TMPDIR", "TMP", "TEMP",
    ))
    for path in set(directories):
        os.makedirs(path, exist_ok=True)
