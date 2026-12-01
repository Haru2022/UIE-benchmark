"""两阶段多人水下图像增强质量标注界面。"""

from __future__ import annotations

import hashlib
import html
import inspect
import json
import os
import threading
import time
from functools import wraps
from pathlib import Path
from urllib.parse import quote

APP_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = APP_DIR / "runtime"
IMAGE_CACHE = RUNTIME_DIR / "image_cache"
STATIC_DIR = APP_DIR / "static"
os.environ.setdefault("GRADIO_TEMP_DIR", str(RUNTIME_DIR / "gradio"))
# Gradio calls its own local startup endpoint, which must bypass external proxies.
for proxy_key in ("NO_PROXY", "no_proxy"):
    bypass = {entry.strip() for entry in os.environ.get(proxy_key, "").split(",") if entry.strip()}
    os.environ[proxy_key] = ",".join(sorted(bypass | {"localhost", "127.0.0.1", "0.0.0.0"}))

import gradio as gr
from PIL import Image

from annotation_core import AnnotationService
from auth_store import AccountStore, validate_username
from image_cache import (
    PAIR_IMAGE_SIDE, TASK1_IMAGE_SIDE, cache_path,
    display_copy as cached_display_copy,
)


SERVICE = AnnotationService()
ACCOUNT_STORE = AccountStore(os.environ.get(
    "ANNOTATION_ACCOUNTS_PATH", str(APP_DIR / "private" / "accounts.json")))
UNSET = "未选择"
TASK_NAMES = {
    "task1": "任务1：场景内最佳增强结果",
    "task2": "任务2：跨场景最佳原始-增强图片对",
}
MAX_RESULTS = 10
_SESSION_RECORDS = {}
_SESSION_REGISTRY_LOCK = threading.Lock()


def session_event(state_offset=0, selection_only=False):
    """Serialize one browser's actions while allowing different users in parallel."""
    def decorate(function):
        signature = inspect.signature(function)

        @wraps(function)
        def ordered(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            request = bound.arguments.get("request")
            key = getattr(request, "session_hash", None)
            if not key:
                return function(*args, **kwargs)
            with _SESSION_REGISTRY_LOCK:
                now = time.monotonic()
                if len(_SESSION_RECORDS) >= 10000:
                    expired = [session for session, record in _SESSION_RECORDS.items()
                               if not record["active"] and now - record["touched"] > 3600]
                    for session in expired:
                        _SESSION_RECORDS.pop(session, None)
                record = _SESSION_RECORDS.setdefault(key, {
                    "lock": threading.Lock(), "active": 0, "touched": now,
                    "username": None, "state": None, "selected": UNSET,
                })
                record["active"] += 1
                record["touched"] = now
            try:
                with record["lock"]:
                    username = request_username(request)
                    if record["username"] != username:
                        record["username"] = username
                        record["state"] = None
                        record["selected"] = UNSET
                    if record["state"] is not None:
                        # Inputs may have been sent before the preceding response.
                        bound.arguments["state"] = record["state"]
                        if "selected" in bound.arguments:
                            bound.arguments["selected"] = record["selected"]
                    output = function(*bound.args, **bound.kwargs)
                    if selection_only:
                        record["selected"] = output[0]
                    else:
                        record["state"] = output[state_offset]
                        record["selected"] = output[state_offset + 4]
                    return output
            finally:
                with _SESSION_REGISTRY_LOCK:
                    record["active"] -= 1
                    record["touched"] = time.monotonic()
        return ordered
    return decorate


def clear_session(request: gr.Request):
    with _SESSION_REGISTRY_LOCK:
        _SESSION_RECORDS.pop(getattr(request, "session_hash", None), None)


def page_token(state):
    if not state or not state.get("items"):
        return ""
    identity = (state["name"], state["dataset"], state["task"],
                state.get("generation"), state["items"][state["idx"]])
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def request_username(request):
    try:
        return validate_username(getattr(request, "username", None))
    except ValueError:
        return None


def owned_state(state, request):
    username = request_username(request)
    return bool(username and state and state.get("name") == username)


def task_options(dataset, selected="task1"):
    unlocked = bool(dataset and SERVICE.task1_complete(dataset))
    choices = [(TASK_NAMES["task1"], "task1")]
    if unlocked:
        choices.append((TASK_NAMES["task2"], "task2"))
    if selected not in {value for _, value in choices}:
        selected = "task1"
    message = ("任务一已结束，任务二已开放；任务一可复查。" if unlocked else
               "任务二尚未开放，请先完成任务一。")
    return gr.update(choices=choices, value=selected), message


def display_copy(source, label=None, *, size=None):
    """缓存展示副本；浏览器只收到不含场景名或方法名的文件路径。"""
    return cached_display_copy(source, label, size=size, cache_dir=IMAGE_CACHE)


def next_images_html(state):
    """Let the browser fetch an already prepared next page without decoding here."""
    index = state["idx"] + 1
    if index >= len(state["items"]):
        return ""
    choices = state["choices"][state["items"][index]]
    jobs = []
    if state["task"] == "task1":
        first = next(iter(choices.values()))
        jobs.append((first["raw_path"], None, None))
        jobs.extend((pair["enhanced_path"], label, TASK1_IMAGE_SIDE)
                    for label, pair in sorted(choices.items()))
    else:
        for pair in choices.values():
            jobs.extend(((pair["raw_path"], None, PAIR_IMAGE_SIDE),
                         (pair["enhanced_path"], None, PAIR_IMAGE_SIDE)))
    urls = []
    for source, label, size in dict.fromkeys(jobs):
        try:
            destination = cache_path(source, label, size=size, cache_dir=IMAGE_CACHE)
            if destination.is_file():
                urls.append("/gradio_api/file=" + quote(str(destination)))
        except OSError:
            # A missing next-page source must not prevent the current page opening.
            continue
    if not urls:
        return ""
    payload = html.escape(json.dumps(urls), quote=True)
    return f'<div hidden data-preload-images="{payload}"></div>'


def image_html(source, caption="", label=None, *, size=None):
    url = "/gradio_api/file=" + quote(str(display_copy(source, label, size=size)))
    return (
        f'<a href="{url}" target="_blank" rel="noopener">'
        f'<img src="{url}" alt="{html.escape(caption, quote=True)}" '
        'style="display:block;width:100%;height:auto;" loading="lazy"></a>'
        + (f'<div class="image-caption">{html.escape(caption)}</div>' if caption else "")
    )


def candidates_html(choices, task, selected=UNSET, context=""):
    cards = []
    for label, pair in sorted(choices.items()):
        if task == "task1":
            content = image_html(pair["enhanced_path"], label, label, size=TASK1_IMAGE_SIDE)
            cards.append(f'<div class="candidate-card">{content}</div>')
        else:
            pressed = "true" if selected == label else "false"
            content = (
                f'<button type="button" class="pair-label" aria-pressed="{pressed}" '
                f'data-label="{label}" data-page-context="{html.escape(context, quote=True)}">{label}</button>'
                '<div class="pair-images">'
                '<div class="pair-image">'
                + image_html(pair["raw_path"], size=PAIR_IMAGE_SIDE)
                + '<span class="pair-kind">原始</span></div><div class="pair-image">'
                + image_html(pair["enhanced_path"], size=PAIR_IMAGE_SIDE)
                + '<span class="pair-kind">增强</span></div></div>'
            )
            active = " is-selected" if selected == label else ""
            cards.append(f'<div class="candidate-card pair-card{active}" data-label="{label}">{content}</div>')
    classes = "candidate-grid task2-grid" if task == "task2" else "candidate-grid"
    attributes = f' data-page-context="{html.escape(context, quote=True)}"' if task == "task2" else ""
    return f'<div class="{classes}"{attributes}>' + "".join(cards) + "</div>"


def selected_label(state, item_id=None):
    item_id = item_id or state["items"][state["idx"]]
    best = state["entries"].get(item_id, {}).get("best")
    for label, pair in state["choices"][item_id].items():
        candidate = pair["method"] if state["task"] == "task1" else {
            "img_name": pair["img_name"], "method": pair["method"]}
        if candidate == best:
            return label
    return UNSET


def button_updates(selected, count, editable=True):
    return [gr.update(value=f"res{index:02d}", visible=index <= count,
                      interactive=editable,
                      variant="primary" if selected == f"res{index:02d}" else "secondary")
            for index in range(1, MAX_RESULTS + 1)]


def empty_render(message="请选择数据集和任务，然后开始标注。"):
    return ({}, message, gr.update(value="", visible=False), "", UNSET,
            "", gr.update(value="开始 / 继续标注"),
            gr.update(interactive=False), gr.update(interactive=False),
            *button_updates(UNSET, 0), "")


def render(state, message="", pending=None):
    if state["task"] == "task2" and not SERVICE.task1_complete(state["dataset"]):
        raise ValueError("任务二已重新锁定，请选择任务一或其他数据集。")
    item_id = state["items"][state["idx"]]
    choices = state["choices"][item_id]
    selected = selected_label(state)
    completed = sum(selected_label(state, item) != UNSET for item in state["items"])
    editable = not (state["task"] == "task1" and SERVICE.task1_complete(state["dataset"]))
    if editable and pending in choices:
        selected = pending
    status = (f"登录账号：**{html.escape(state['name'])}**｜"
              f"数据集：`{html.escape(state['dataset'])}`｜{TASK_NAMES[state['task']]}｜"
              f"当前进度：**{state['idx'] + 1}/{len(state['items'])}**"
              f"（已完成 {completed} 组）")
    if not editable:
        status += "｜任务一已结束，当前为复查模式"
    if message:
        status += f"　{message}"
    first_pair = next(iter(choices.values()))
    raw = (image_html(first_pair["raw_path"], "原始图片")
           if state["task"] == "task1" else "")
    instruction = ("选择当前场景中整体视觉质量最佳的增强结果。" if state["task"] == "task1"
                   else "点击图片对上方的 res 编号选择；编号和边框高亮表示已选中。")
    return (state, status, gr.update(value=raw, visible=state["task"] == "task1"),
            candidates_html(choices, state["task"], selected, page_token(state)) + next_images_html(state), selected, instruction,
            gr.update(value="退出标注（保存）"),
            gr.update(interactive=True), gr.update(interactive=True),
            *button_updates(selected, len(choices) if state["task"] == "task1" else 0, editable), page_token(state))


def save_active(state, selected, request):
    if not owned_state(state, request):
        raise ValueError("登录身份与标注状态不一致，请重新加载。")
    if state["task"] == "task1" and SERVICE.task1_complete(state["dataset"]):
        return state
    if state["task"] == "task2" and not SERVICE.task1_complete(state["dataset"]):
        raise ValueError("任务二已重新锁定，当前答案不能保存。")
    if selected == UNSET:
        return state
    return SERVICE.save_selection(state, selected)


def render_error(state, selected, request, message):
    if not owned_state(state, request):
        return empty_render(message)
    try:
        if state["task"] == "task2" and not SERVICE.task1_complete(state["dataset"]):
            return empty_render(message)
        return render(state, message, pending=selected)
    except (OSError, ValueError, RuntimeError):
        return empty_render(message)


@session_event()
def toggle_annotation(state, dataset, task, selected, request: gr.Request):
    if not request_username(request):
        return empty_render("登录状态无效，请重新登录。")
    try:
        if state:
            save_active(state, selected, request)
            return empty_render("已保存并退出标注，可选择数据集和任务后重新开始。")
        loaded = SERVICE.build_state(request_username(request), dataset, task)
        if not loaded["items"]:
            return empty_render("当前数据集没有齐备的增强结果。")
        return render(loaded, "已加载进度")
    except (OSError, ValueError, RuntimeError) as exc:
        return render_error(state, selected, request, f"⚠️ {exc}") if state else empty_render(f"⚠️ {exc}")


def navigate(direction, state, selected, request, page_context=None):
    if not state or not owned_state(state, request):
        return empty_render("请先开始标注。")
    try:
        if page_context is not None and page_context != page_token(state):
            return render(state, "⚠️ 页面已更新，请在当前组操作。", pending=selected)
        state = save_active(state, selected, request)
        if direction > 0 and selected_label(state) == UNSET:
            return render(state, "⚠️ 请先选择一个最佳结果。")
        state["idx"] = min(max(state["idx"] + direction, 0), len(state["items"]) - 1)
        return render(state, "已保存" if state["task"] == "task2" or
                      not SERVICE.task1_complete(state["dataset"]) else "复查")
    except (OSError, ValueError, RuntimeError) as exc:
        return render_error(state, selected, request, f"⚠️ {exc}")


@session_event()
def go_next(state, selected, request: gr.Request, page_context=None):
    return navigate(1, state, selected, request, page_context)


@session_event()
def go_prev(state, selected, request: gr.Request, page_context=None):
    return navigate(-1, state, selected, request, page_context)


@session_event(state_offset=3)
def change_dataset(dataset, state, selected, request: gr.Request):
    if state and not owned_state(state, request):
        return (gr.update(value=dataset), gr.update(), gr.update(),
                *empty_render("登录身份与标注状态不一致，请重新加载。"))
    try:
        if state:
            save_active(state, selected, request)
    except (OSError, ValueError, RuntimeError) as exc:
        # Do not discard an active answer if saving fails.
        return (gr.update(value=state["dataset"]), gr.update(), gr.update(),
                *render_error(state, selected, request, f"⚠️ 数据集未切换：{exc}"))
    try:
        options, lock_message = task_options(dataset)
    except (OSError, ValueError, RuntimeError) as exc:
        options = gr.update(choices=[(TASK_NAMES["task1"], "task1")], value="task1")
        lock_message = f"⚠️ {exc}"
    return (gr.update(value=dataset), options, lock_message,
            *empty_render("已切换数据集，请开始标注。"))


@session_event(state_offset=1)
def change_task(task, state, selected, request: gr.Request):
    if state and not owned_state(state, request):
        return (gr.update(value=task), *empty_render("登录身份与标注状态不一致，请重新加载。"))
    try:
        if state:
            save_active(state, selected, request)
    except (OSError, ValueError, RuntimeError) as exc:
        return (gr.update(value=state["task"]),
                *render_error(state, selected, request, f"⚠️ 任务未切换：{exc}"))
    return (gr.update(value=task), *empty_render("已切换任务，请开始标注。"))


@session_event()
def select_task2_pair(state, selected, evt: gr.EventData, request: gr.Request):
    if not owned_state(state, request):
        return empty_render("登录身份与标注状态不一致，请重新开始标注。")
    try:
        if state["task"] != "task2":
            return render(state, "请使用任务一的选择按钮。", pending=selected)
        if not SERVICE.task1_complete(state["dataset"]):
            return empty_render("任务二已重新锁定，请重新选择任务。")
        payload = getattr(evt, "_data", None)
        if not isinstance(payload, dict):
            return render(state, "请选择图片对上方的 res 编号。", pending=selected)
        if payload.get("page_context") != page_token(state):
            return render(state, "页面已更新，该选择未应用；请在当前组重新选择。", pending=selected)
        label = payload.get("label")
        choices = state["choices"][state["items"][state["idx"]]]
        if not isinstance(label, str) or label not in choices:
            return render(state, "请选择当前组的图片对。", pending=selected)
        return render(state, pending=label)
    except (OSError, ValueError, RuntimeError) as exc:
        return render_error(state, selected, request, f"⚠️ {exc}")


def make_selector(index):
    @session_event(selection_only=True)
    def select(state, request: gr.Request, page_context=None, selected=UNSET):
        if not owned_state(state, request):
            return UNSET, *button_updates(UNSET, 0), "请先开始标注。"
        if state["task"] == "task2" and not SERVICE.task1_complete(state["dataset"]):
            return UNSET, *button_updates(UNSET, 0), "任务二已重新锁定，请重新选择任务。"
        editable = not (state["task"] == "task1" and SERVICE.task1_complete(state["dataset"]))
        count = len(state["choices"][state["items"][state["idx"]]])
        if page_context is not None and page_context != page_token(state):
            choices = state["choices"][state["items"][state["idx"]]]
            value = selected if selected in choices else selected_label(state)
            return (value, *button_updates(value, count, editable),
                    "⚠️ 页面已更新，该选择未应用；请在当前组重新选择。")
        if not editable:
            value = selected_label(state)
        else:
            value = f"res{index:02d}" if index <= count else UNSET
        return value, *button_updates(value, count, editable), gr.update()
    return select


def load_identity(dataset, request: gr.Request):
    username = request_username(request)
    try:
        options, message = task_options(dataset)
    except (OSError, ValueError, RuntimeError) as exc:
        options, message = gr.update(value="task1"), f"⚠️ {exc}"
    return gr.update(choices=[username] if username else [], value=username), options, message


def create_demo():
    datasets = SERVICE.list_datasets()
    default = "seahi_dataset_dev" if "seahi_dataset_dev" in datasets else (
        datasets[0] if datasets else None)
    css = """
    .candidate-grid { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:8px; }
    .candidate-card { border:1px solid #ddd; border-radius:6px; overflow:hidden; }
    .image-caption, .pair-label { text-align:center; font-weight:600; padding:4px; background:#f6f6f6; }
    @media(max-width:900px) { .candidate-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
    """ + (STATIC_DIR / "task2_layout.css").read_text(encoding="utf-8")
    layout_js = (STATIC_DIR / "task2_layout.js").read_text(encoding="utf-8")
    card_click_js = "if (!window.annotationTask2Layout) {\n(" + layout_js + ")();\n}\n" + """
    element.addEventListener('click', (event) => {
        const button = event.target.closest('button.pair-label[data-label]');
        if (!button || !element.contains(button)) return;
        const grid = button.closest('.task2-grid');
        if (!grid || button.disabled) return;
        if (window.annotationTask2Layout) {
            window.annotationTask2Layout.setSelection(grid, button.dataset.label);
        }
        trigger('click', {label: button.dataset.label, page_context: button.dataset.pageContext});
    });
    watch('value', () => window.annotationTask2Layout?.refresh());
    const prefetched = new Map();
    function preloadNext() {
        const metadata = element.querySelector('[data-preload-images]');
        if (!metadata) return;
        let urls;
        try { urls = JSON.parse(metadata.dataset.preloadImages); }
        catch (_) { return; }
        for (const url of urls) {
            if (typeof url !== 'string' || !url.startsWith('/gradio_api/file=')
                || prefetched.has(url)) continue;
            const picture = new window.Image();
            picture.decoding = 'async';
            picture.src = url;
            prefetched.set(url, picture);
            if (prefetched.size > 40) prefetched.delete(prefetched.keys().next().value);
        }
    }
    watch('value', () => requestAnimationFrame(preloadNext));
    requestAnimationFrame(preloadNext);
    """
    with gr.Blocks(title="UIE 两阶段多人质量标注") as demo:
        with gr.Column(elem_id="annotation-app"):
            gr.Markdown("# 水下图像增强两阶段多人质量标注", elem_id="annotation-title")
            state = gr.State({})
            selected = gr.State(UNSET)
            page_context = gr.Textbox(value="", visible=False)
            with gr.Row(elem_id="annotation-controls"):
                name = gr.Dropdown(choices=[], interactive=False, label="当前登录评测人员", scale=2,
                                   elem_id="annotation-account")
                dataset = gr.Dropdown(choices=datasets, value=default, label="数据集", scale=1,
                                      elem_id="annotation-dataset")
                toggle = gr.Button("开始 / 继续标注", variant="primary", scale=1,
                                   elem_id="annotation-toggle")
                task = gr.Dropdown(choices=[(TASK_NAMES["task1"], "task1")], value="task1",
                                   label="任务选择", scale=2, elem_id="annotation-task")
                gr.Button("退出登录", link="/logout", scale=1, elem_id="annotation-logout")
            lock_status = gr.Markdown(elem_id="lock-status")
            status = gr.Markdown("请选择数据集和任务，然后开始标注。", elem_id="annotation-status")
            with gr.Row(elem_id="annotation-nav"):
                previous = gr.Button("← 上一组（自动保存）", interactive=False)
                following = gr.Button("下一组（校验完整）→", variant="primary", interactive=False)
            with gr.Row():
                raw = gr.HTML(visible=False)
                with gr.Column(scale=4):
                    grid = gr.HTML(elem_id="candidate-display", js_on_load=card_click_js)
                    instruction = gr.Markdown(elem_id="annotation-instruction")
                    buttons = []
                    with gr.Column(elem_id="task1-choices"):
                        for row in range(2):
                            with gr.Row():
                                for column in range(5):
                                    buttons.append(gr.Button(f"res{row * 5 + column + 1:02d}", visible=False))
            gr.Markdown("翻页、切换任务或退出标注时保存。退出登录前请先退出标注。", elem_id="annotation-hint")
        outputs = [state, status, raw, grid, selected, instruction, toggle, previous, following,
                   *buttons, page_context]
        events = {"concurrency_id": "annotation", "concurrency_limit": int(
            os.environ.get("ANNOTATION_CONCURRENCY", "8"))}
        demo.load(load_identity, inputs=[dataset], outputs=[name, task, lock_status])
        demo.unload(clear_session)
        toggle.click(toggle_annotation, [state, dataset, task, selected], outputs, **events)
        previous.click(go_prev, [state, selected, page_context], outputs, **events)
        following.click(go_next, [state, selected, page_context], outputs, **events)
        dataset.input(change_dataset, [dataset, state, selected],
                      [dataset, task, lock_status, *outputs], **events)
        task.input(change_task, [task, state, selected], [task, *outputs], **events)
        grid.click(select_task2_pair, [state, selected], outputs,
                   trigger_mode="always_last", show_progress="hidden", **events)
        for index, button in enumerate(buttons, start=1):
            button.click(make_selector(index), [state, page_context, selected],
                         [selected, *buttons, status], **events)
    return demo, css


def main():
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    gradio_cache = RUNTIME_DIR / "gradio"
    gradio_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GRADIO_TEMP_DIR", str(gradio_cache))
    if not ACCOUNT_STORE.has_users():
        raise SystemExit("尚未创建账号，请先运行 ./start_app.sh --add-user <用户名>")
    SERVICE.initialize()
    demo, css = create_demo()
    demo.queue(default_concurrency_limit=int(os.environ.get("ANNOTATION_CONCURRENCY", "8"))).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7864")),
        allowed_paths=[str(IMAGE_CACHE)],
        auth=ACCOUNT_STORE.verify,
        auth_message="请输入管理员分配的个人评测账号和密码。",
        css=css,
    )


if __name__ == "__main__":
    main()
