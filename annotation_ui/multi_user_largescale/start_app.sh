#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${PROJECT_ROOT}/runtime_env.sh"
APP_PATH="${SCRIPT_DIR}/annotation_app.py"
USER_TOOL="${SCRIPT_DIR}/manage_users.py"
PYTHON_BIN="${BENCH_UI_PYTHON:-${UIE_ENV_ROOT}/bench_ui/bin/python}"
RUNTIME_DIR="${SCRIPT_DIR}/runtime"
ACCOUNTS_PATH="${ANNOTATION_ACCOUNTS_PATH:-${SCRIPT_DIR}/private/accounts.json}"
ADMIN_SECRET_PATH="${ANNOTATION_ADMIN_SECRET_PATH:-${SCRIPT_DIR}/private/admin_secret.json}"
APP_PID=""
SELECTED_PORT=""
EXACT_PORT=0

usage() {
    echo "用法："
    echo "  $0 [起始端口]              启动多人标注服务（默认 7864）"
    echo "  $0 --exact-port <端口>      固定端口启动，占用时直接报错"
    echo "  $0 --prepare-cache [数据集] 提前生成展示图片（默认全部数据集）"
    echo "  $0 --add-user <用户名>      添加账号或修改密码"
    echo "  $0 --remove-user <用户名>   删除账号"
    echo "  $0 --list-users             列出账号"
    echo "  $0 --init-admin             首次设置账户管理验证密码"
    echo "  $0 --change-admin-password  修改账户管理验证密码"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi


# Keep temporary files and dependency caches inside this project.
export TMPDIR="${RUNTIME_DIR}/tmp"
export TMP="${TMPDIR}" TEMP="${TMPDIR}"
export XDG_CACHE_HOME="${RUNTIME_DIR}/cache"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export HF_ASSETS_CACHE="${HF_HOME}/assets"
export HF_XET_CACHE="${HF_HOME}/xet"
export GRADIO_TEMP_DIR="${RUNTIME_DIR}/gradio"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export GRADIO_ANALYTICS_ENABLED=False
mkdir -p -- "${TMPDIR}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${GRADIO_TEMP_DIR}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "[错误] Python 不存在或不可执行: ${PYTHON_BIN}" >&2
    echo "可通过 BENCH_UI_PYTHON=/path/to/python 指定解释器。" >&2
    exit 1
fi

run_user_tool() {
    env ANNOTATION_ACCOUNTS_PATH="${ACCOUNTS_PATH}" \
        ANNOTATION_ADMIN_SECRET_PATH="${ADMIN_SECRET_PATH}" \
        "${PYTHON_BIN}" "${USER_TOOL}" "$@"
}

case "${1:-}" in
    --prepare-cache)
        if (( $# > 2 )); then usage >&2; exit 2; fi
        cache_args=()
        if (( $# == 2 )); then cache_args+=(--dataset "$2"); fi
        "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_display_cache.py" "${cache_args[@]}"
        exit $?
        ;;
    --add-user)
        if (( $# != 2 )); then usage >&2; exit 2; fi
        run_user_tool add "$2"
        exit $?
        ;;
    --remove-user)
        if (( $# != 2 )); then usage >&2; exit 2; fi
        run_user_tool remove "$2"
        exit $?
        ;;
    --list-users)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        run_user_tool list
        exit $?
        ;;
    --init-admin)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        run_user_tool init-admin
        exit $?
        ;;
    --change-admin-password)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        run_user_tool change-admin
        exit $?
        ;;
esac

if [[ "${1:-}" == "--exact-port" ]]; then
    if (( $# != 2 )); then usage >&2; exit 2; fi
    EXACT_PORT=1
    START_PORT="$2"
else
    if (( $# > 1 )); then usage >&2; exit 2; fi
    START_PORT="${1:-${GRADIO_SERVER_PORT:-7864}}"
fi

if [[ ! "${START_PORT}" =~ ^[0-9]{1,5}$ ]]; then
    echo "[错误] 非法端口: ${START_PORT}" >&2
    usage >&2
    exit 2
fi
START_PORT=$((10#${START_PORT}))
if (( START_PORT < 1 || START_PORT > 65535 )); then
    echo "[错误] 非法端口: ${START_PORT}" >&2
    exit 2
fi

if [[ ! -f "${APP_PATH}" ]]; then
    echo "[错误] 找不到多人标注应用: ${APP_PATH}" >&2
    exit 1
fi

if ! run_user_tool has-admin; then
    echo "[错误] 尚未初始化账户管理验证密码。请先运行：" >&2
    echo "  $0 --init-admin" >&2
    exit 1
fi

if ! run_user_tool has-users; then
    echo "[错误] 尚未创建账号。请先运行：" >&2
    echo "  $0 --add-user <用户名>" >&2
    exit 1
fi

port_is_busy() {
    "${PYTHON_BIN}" - "$1" <<'PY'
import errno
import socket
import sys

try:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("0.0.0.0", int(sys.argv[1])))
except OSError as error:
    if error.errno == errno.EADDRINUSE:
        sys.exit(0)
    print(f"[错误] 无法检查端口 {sys.argv[1]}: {error}", file=sys.stderr)
    sys.exit(2)
sys.exit(1)
PY
}

SELECTED_PORT="${START_PORT}"
while true; do
    if port_is_busy "${SELECTED_PORT}"; then
        if (( EXACT_PORT )); then
            echo "[错误] 端口 ${SELECTED_PORT} 已占用，未启动服务。" >&2
            exit 1
        fi
    else
        port_status=$?
        if (( port_status == 1 )); then break; fi
        exit "${port_status}"
    fi
    echo "[启动] 端口 ${SELECTED_PORT} 已占用，尝试下一个端口。"
    if (( SELECTED_PORT == 65535 )); then
        echo "[错误] 没有可继续尝试的端口。" >&2
        exit 1
    fi
    ((SELECTED_PORT += 1))
done

cleanup() {
    trap - EXIT INT TERM HUP
    if [[ -n "${APP_PID}" ]] && kill -0 "${APP_PID}" 2>/dev/null; then
        echo
        echo "[关闭] 正在停止多人标注 UI 及其子进程（PID ${APP_PID}）..."
        kill -TERM -- "-${APP_PID}" 2>/dev/null \
            || kill -TERM "${APP_PID}" 2>/dev/null || true
        for _ in {1..50}; do
            if ! kill -0 "${APP_PID}" 2>/dev/null; then break; fi
            sleep 0.1
        done
        if kill -0 "${APP_PID}" 2>/dev/null; then
            kill -KILL -- "-${APP_PID}" 2>/dev/null \
                || kill -KILL "${APP_PID}" 2>/dev/null || true
        fi
        wait "${APP_PID}" 2>/dev/null || true
    fi
    if [[ -n "${SELECTED_PORT}" ]]; then
        if port_is_busy "${SELECTED_PORT}"; then
            echo "[警告] 端口 ${SELECTED_PORT} 仍被其他进程占用。" >&2
        else
            port_status=$?
            if (( port_status == 1 )); then
                echo "[关闭] 端口 ${SELECTED_PORT} 已释放。"
            fi
        fi
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

echo "[启动] 使用账号库: ${ACCOUNTS_PATH}"
echo "[启动] 使用端口: ${SELECTED_PORT}"
echo "[启动] 访问地址: http://127.0.0.1:${SELECTED_PORT}（远程访问请使用服务器 IP）"
if [[ -t 0 ]]; then
    echo "[启动] 按 Ctrl+C、Ctrl+D 或 D 退出。"
fi

setsid env \
    ANNOTATION_ACCOUNTS_PATH="${ACCOUNTS_PATH}" \
    GRADIO_SERVER_PORT="${SELECTED_PORT}" \
    "${PYTHON_BIN}" "${APP_PATH}" &
APP_PID=$!

if [[ -t 0 ]]; then
    while kill -0 "${APP_PID}" 2>/dev/null; do
        key=""
        if IFS= read -rsn1 -t 1 key; then
            if [[ "${key}" == "d" || "${key}" == "D" ]]; then
                echo
                echo "[退出] 收到 D。"
                exit 0
            fi
        else
            read_status=$?
            if (( read_status == 1 )); then
                echo
                echo "[退出] 收到 Ctrl+D。"
                exit 0
            fi
        fi
    done
fi

if wait "${APP_PID}"; then
    app_status=0
else
    app_status=$?
fi
APP_PID=""
exit "${app_status}"
