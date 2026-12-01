#!/usr/bin/env bash
# Source this file before launching a project Python process.

UIE_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export UIE_ENV_ROOT="${UIE_ENV_ROOT:-${UIE_PROJECT_ROOT}/runtime/conda/envs}"
export UIE_CACHE_ROOT="${UIE_CACHE_ROOT:-${UIE_PROJECT_ROOT}/runtime/cache}"
export UIE_TMP_DIR="${UIE_TMP_DIR:-${UIE_PROJECT_ROOT}/runtime/tmp}"
export TORCH_HOME="${TORCH_HOME:-${UIE_CACHE_ROOT}/torch}"
export HF_HOME="${HF_HOME:-${UIE_CACHE_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_ASSETS_CACHE="${HF_ASSETS_CACHE:-${HF_HOME}/assets}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${UIE_CACHE_ROOT}/pip}"
export GRADIO_TEMP_DIR="${GRADIO_TEMP_DIR:-${UIE_CACHE_ROOT}/gradio}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${UIE_CACHE_ROOT}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${UIE_CACHE_ROOT}/matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${UIE_CACHE_ROOT}/numba}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${UIE_CACHE_ROOT}/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${UIE_CACHE_ROOT}/torch_extensions}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${UIE_CACHE_ROOT}/cuda}"
export TMPDIR="${TMPDIR:-${UIE_TMP_DIR}}"
export TMP="${TMP:-${UIE_TMP_DIR}}"
export TEMP="${TEMP:-${UIE_TMP_DIR}}"
export PYTHONDONTWRITEBYTECODE=1
export GRADIO_ANALYTICS_ENABLED="${GRADIO_ANALYTICS_ENABLED:-False}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
# Every UI must bypass external proxies for Gradio's local startup probe.
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}localhost,127.0.0.1,0.0.0.0"
export no_proxy="${no_proxy:+${no_proxy},}localhost,127.0.0.1,0.0.0.0"

mkdir -p -- "${UIE_TMP_DIR}" "${UIE_CACHE_ROOT}/annotations" \
    "${TORCH_HOME}" "${HF_HOME}" "${HF_HUB_CACHE}" "${HUGGINGFACE_HUB_CACHE}" \
    "${HF_ASSETS_CACHE}" "${PIP_CACHE_DIR}" "${GRADIO_TEMP_DIR}" \
    "${XDG_CACHE_HOME}" "${MPLCONFIGDIR}" "${NUMBA_CACHE_DIR}" \
    "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" "${CUDA_CACHE_PATH}" \
    "${TMPDIR}" "${TMP}" "${TEMP}"
