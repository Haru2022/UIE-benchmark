"""带独立账号认证和并发保护的多人水下图像质量标注 UI。"""

import fcntl
import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from urllib.parse import quote


APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(APP_DIR))
DATASETS_ROOT = os.path.join(BASE, "uies_eval", "datasets")
ANN_DIR = os.path.join(APP_DIR, "annotation_results")
MAP_DIR = os.path.join(APP_DIR, "method_mappings")
PRIVATE_DIR = os.path.join(APP_DIR, "private")
ACCOUNTS_PATH = os.environ.get(
    "ANNOTATION_ACCOUNTS_PATH", os.path.join(PRIVATE_DIR, "accounts.json"))
RUNTIME_DIR = os.path.join(APP_DIR, "runtime")
TMP = os.path.join(RUNTIME_DIR, "image_cache")
GRADIO_TMP = os.path.join(RUNTIME_DIR, "gradio")

os.makedirs(TMP, exist_ok=True)
os.makedirs(GRADIO_TMP, exist_ok=True)
os.environ.setdefault("GRADIO_TEMP_DIR", GRADIO_TMP)

import gradio as gr
from PIL import Image, ImageDraw, ImageFont

from auth_store import AccountStore, validate_username


IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
UNSET = "未选择"
MAX_PAIRS = 5
MAX_RESULTS = MAX_PAIRS * 2
ACCOUNT_STORE = AccountStore(ACCOUNTS_PATH)


# ---------------- 通用文件操作 ----------------
@contextmanager
def file_lock(lock_path, exclusive=True):
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    if os.fstat(fd).st_uid == os.geteuid():
        os.fchmod(fd, 0o600)
    with os.fdopen(fd, "r+") as lock_file:
        fcntl.flock(lock_file.fileno(),
                    fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def atomic_write_json(path, data):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.",
                                    suffix=".tmp", dir=parent, text=True)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------- 数据发现 ----------------
def list_by_stem(directory):
    out = {}
    if os.path.isdir(directory):
        for filename in os.listdir(directory):
            if filename.lower().endswith(IMG_EXT):
                out[os.path.splitext(filename)[0]] = os.path.join(directory, filename)
    return out


def list_datasets():
    if not os.path.isdir(DATASETS_ROOT):
        return []
    return sorted(name for name in os.listdir(DATASETS_ROOT)
                  if os.path.isdir(os.path.join(DATASETS_ROOT, name)))


def methods_of(dataset):
    result_root = os.path.join(DATASETS_ROOT, dataset, "res", "imgs")
    if not os.path.isdir(result_root):
        return []
    return sorted(name for name in os.listdir(result_root)
                  if os.path.isdir(os.path.join(result_root, name)))


def dataset_assets(dataset):
    dataset_root = os.path.join(DATASETS_ROOT, dataset)
    methods = methods_of(dataset)
    raw_map = list_by_stem(os.path.join(dataset_root, "input"))
    result_root = os.path.join(dataset_root, "res", "imgs")
    candidates = {m: list_by_stem(os.path.join(result_root, m)) for m in methods}
    stems = (sorted(set(raw_map).intersection(*[set(v) for v in candidates.values()]))
             if candidates else [])
    return methods, raw_map, candidates, stems


# ---------------- 启动时完整初始化 mapping ----------------
def mapping_path(dataset):
    return os.path.join(MAP_DIR, f"{dataset}.json")


def load_mappings(dataset):
    path = mapping_path(dataset)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _validate_mapping(dataset, img_name, mapping, methods):
    expected_labels = {f"res{i:02d}" for i in range(1, len(methods) + 1)}
    if not isinstance(mapping, dict) or set(mapping) != set(methods):
        raise RuntimeError(
            f"{dataset}/{img_name} 的已有 method_mapping 与当前方法目录不一致")
    if set(mapping.values()) != expected_labels:
        raise RuntimeError(
            f"{dataset}/{img_name} 的已有 method_mapping 含无效或重复 res 标号")


def initialize_all_mappings():
    """补全全部可标注图片；已有映射只校验、不重排。"""
    os.makedirs(MAP_DIR, exist_ok=True)
    reports = []
    with file_lock(os.path.join(MAP_DIR, ".initialize.lock"), exclusive=True):
        for dataset in list_datasets():
            methods, raw_map, _, stems = dataset_assets(dataset)
            if not methods:
                reports.append(f"{dataset}: 0 个方法，跳过")
                continue
            if len(methods) > MAX_RESULTS:
                raise RuntimeError(
                    f"{dataset} 有 {len(methods)} 个方法，超过界面上限 {MAX_RESULTS}")
            path = mapping_path(dataset)
            mappings = load_mappings(dataset)
            if not isinstance(mappings, dict):
                raise RuntimeError(f"mapping 文件格式错误: {path}")
            added = 0
            for stem in stems:
                img_name = os.path.basename(raw_map[stem])
                if img_name in mappings:
                    _validate_mapping(dataset, img_name, mappings[img_name], methods)
                    continue
                shuffled = list(methods)
                random.Random(f"{dataset}:{img_name}").shuffle(shuffled)
                mappings[img_name] = {
                    method: f"res{i + 1:02d}"
                    for i, method in enumerate(shuffled)
                }
                added += 1
            if added or not os.path.exists(path):
                atomic_write_json(path, mappings)
            reports.append(
                f"{dataset}: {len(methods)} 个方法，{len(stems)} 张图片，新增 {added} 条映射")
    return reports


# ---------------- 每个账号独立的标注结果 ----------------
def json_path(username, dataset):
    username = validate_username(username)
    return os.path.join(ANN_DIR, dataset, f"{username}_eval.json")


def _new_result(username):
    return {"label_volunteer_name": username, "label_info": []}


def _load_json_unlocked(username, dataset):
    path = json_path(username, dataset)
    if not os.path.exists(path):
        return _new_result(username)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("label_volunteer_name", username)
    data.setdefault("label_info", [])
    return data


def load_json(username, dataset):
    path = json_path(username, dataset)
    with file_lock(path + ".lock", exclusive=False):
        return _load_json_unlocked(username, dataset)


def get_entry(data, img_name):
    for entry in data["label_info"]:
        if entry["img_name"] == img_name:
            return entry
    return None


def persist_entry(username, dataset, entry):
    """锁内读取最新文件并只合并当前图片，避免多标签页覆盖其他图片。"""
    path = json_path(username, dataset)
    with file_lock(path + ".lock", exclusive=True):
        latest = _load_json_unlocked(username, dataset)
        old = get_entry(latest, entry["img_name"])
        if old is None:
            latest["label_info"].append(entry)
        else:
            old.clear()
            old.update(entry)
        atomic_write_json(path, latest)
        return latest


def ensure_entry(state, img_name):
    data = state["data"]
    entry = get_entry(data, img_name)
    changed = False
    if entry is None:
        entry = {"img_name": img_name}
        data["label_info"].append(entry)
        changed = True
    if "method_mapping" not in entry:
        mapping = load_mappings(state["dataset"]).get(img_name)
        if mapping is None:
            raise RuntimeError(
                f"{state['dataset']}/{img_name} 缺少预初始化 mapping，请重启服务")
        entry["method_mapping"] = mapping
        changed = True
    if changed:
        state["data"] = persist_entry(state["name"], state["dataset"], entry)
        entry = get_entry(state["data"], img_name)
    return entry


def is_complete(entry, n_pairs):
    return bool(entry and entry.get("best") and len(entry.get("comp", [])) == n_pairs)


def build_state(username, dataset):
    if dataset not in list_datasets():
        raise ValueError(f"未知数据集: {dataset}")
    methods, raw_map, candidates, stems = dataset_assets(dataset)
    images = [os.path.basename(raw_map[stem]) for stem in stems]
    data = load_json(username, dataset)
    n_pairs = len(methods) // 2
    idx = 0
    for i, img_name in enumerate(images):
        if not is_complete(get_entry(data, img_name), n_pairs):
            idx = i
            break
    return {
        "name": username,
        "dataset": dataset,
        "methods": methods,
        "cand": candidates,
        "raw": raw_map,
        "images": images,
        "idx": idx,
        "data": data,
    }


# ---------------- 图片展示 ----------------
def label_copy(src, label):
    """生成带 res 标号的缓存副本，缓存键包含完整源路径。"""
    try:
        stat = os.stat(src)
        key = f"{os.path.realpath(src)}:{stat.st_mtime_ns}:{stat.st_size}:{label}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
        ext = os.path.splitext(src)[1].lower() or ".png"
        dst = os.path.join(TMP, f"{label}_{digest}{ext}")
        if os.path.exists(dst):
            return dst
        img = Image.open(src).convert("RGB")
        draw = ImageDraw.Draw(img)
        size = max(18, img.width // 12)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except Exception:
            font = ImageFont.load_default()
        pad = max(4, size // 3)
        bbox = draw.textbbox((0, 0), label, font=font)
        draw.rectangle([0, 0, bbox[2] - bbox[0] + 2 * pad,
                        bbox[3] - bbox[1] + 2 * pad], fill=(0, 0, 0))
        draw.text((pad, pad), label, fill=(255, 255, 0), font=font)
        fd, tmp_path = tempfile.mkstemp(prefix=".image.", suffix=ext, dir=TMP)
        os.close(fd)
        try:
            os.chmod(tmp_path, 0o600)
            img.save(tmp_path)
            os.replace(tmp_path, dst)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        return dst
    except Exception:
        return src


def _cell(path, caption):
    url = "/gradio_api/file=" + quote(path)
    return ('<div style="border:1px solid #ddd;border-radius:6px;overflow:hidden;">'
            f'<a href="{url}" target="_blank">'
            f'<img src="{url}" style="width:100%;display:block;" loading="lazy"></a>'
            f'<div style="text-align:center;font-weight:600;padding:4px;background:#f6f6f6;">{caption}</div></div>')


def grid_html(items, cols=5, label_imgs=True):
    cells = "".join(_cell(label_copy(path, label) if label_imgs else path, label)
                    for label, path in items)
    cols = min(max(len(items), 1), cols)
    return (f'<div style="display:grid;grid-template-columns:repeat({cols},1fr);gap:8px;">'
            + cells + "</div>")


# ---------------- 控件渲染 ----------------
def best_button_updates(selected, n_results):
    return [
        gr.update(value=f"res{i:02d}", visible=i <= n_results,
                  variant="primary" if selected == f"res{i:02d}" else "secondary")
        for i in range(1, MAX_RESULTS + 1)
    ]


def pair_button_updates(selected_values, n_results):
    half = n_results // 2
    updates = []
    for k in range(MAX_PAIRS):
        if k < half:
            upper = f"res{k + 1:02d}"
            lower = f"res{k + 1 + half:02d}"
            selected = selected_values[k]
            updates.extend([
                gr.update(value=upper, visible=True,
                          variant="primary" if selected == upper else "secondary"),
                gr.update(value=lower, visible=True,
                          variant="primary" if selected == lower else "secondary"),
            ])
        else:
            updates.extend([gr.update(visible=False, variant="secondary"),
                            gr.update(visible=False, variant="secondary")])
    return updates


def render(state, msg=""):
    data, images, idx = state["data"], state["images"], state["idx"]
    candidates, raw_map, methods = state["cand"], state["raw"], state["methods"]
    n = len(methods)
    half = n // 2
    img_name = images[idx]
    stem = os.path.splitext(img_name)[0]
    entry = ensure_entry(state, img_name)
    mapping = entry["method_mapping"]
    reverse = {value: method for method, value in mapping.items()}
    res_labels = [f"res{i:02d}" for i in range(1, n + 1)]
    raw_html = grid_html([("原始图片", raw_map[stem])], cols=1, label_imgs=False)
    items = [(label, candidates[reverse[label]][stem]) for label in res_labels]

    best_value = mapping.get(entry.get("best", ""), UNSET)
    comp = entry.get("comp", [])
    pair_values = []
    for k in range(MAX_PAIRS):
        value = UNSET
        if k < half:
            a, b = k + 1, k + 1 + half
            if f"{a}-{b}" in comp:
                value = f"res{a:02d}"
            elif f"{b}-{a}" in comp:
                value = f"res{b:02d}"
        pair_values.append(value)

    completed = sum(1 for image in images
                    if is_complete(get_entry(data, image), half))
    status = (f"登录账号：**{state['name']}**｜数据集：`{state['dataset']}`｜"
              f"当前进度：**{idx + 1}/{len(images)}**（已完成 {completed} 张）｜"
              f"图片：`{img_name}`" + (f"　　{msg}" if msg else ""))
    return (state, status, raw_html, grid_html(items),
            best_value, *pair_values,
            *best_button_updates(best_value, n),
            *pair_button_updates(pair_values, n))


def no_render(state, msg):
    button_count = MAX_RESULTS + MAX_PAIRS * 2
    return (state, msg, "", "", UNSET, *[UNSET] * MAX_PAIRS,
            *[gr.update()] * button_count)


def apply_inputs(state, best_value, pair_values):
    half = len(state["methods"]) // 2
    entry = ensure_entry(state, state["images"][state["idx"]])
    reverse = {value: method for method, value in entry["method_mapping"].items()}
    if best_value and best_value != UNSET:
        entry["best"] = reverse[best_value]
    else:
        entry.pop("best", None)
    comp = []
    for k in range(half):
        a, b = k + 1, k + 1 + half
        value = pair_values[k]
        if value == f"res{a:02d}":
            comp.append(f"{a}-{b}")
        elif value == f"res{b:02d}":
            comp.append(f"{b}-{a}")
    entry["comp"] = comp
    state["data"] = persist_entry(state["name"], state["dataset"], entry)
    return get_entry(state["data"], entry["img_name"])


# ---------------- 身份和事件 ----------------
def request_username(request):
    try:
        return validate_username(getattr(request, "username", None))
    except ValueError:
        return None


def load_identity(request: gr.Request):
    username = request_username(request)
    return gr.update(choices=[username] if username else [], value=username)


def go_load(dataset, request: gr.Request):
    username = request_username(request)
    if not username:
        return no_render({}, "⚠️ 登录状态无效，请重新登录")
    try:
        state = build_state(username, dataset)
    except (OSError, ValueError, RuntimeError) as exc:
        return no_render({}, f"⚠️ {exc}")
    if not state["images"]:
        return no_render(state, f"⚠️ `{dataset}` 下没有齐备候选结果")
    return render(state, "✅ 已加载进度")


def _owned_state(state, request):
    username = request_username(request)
    return bool(username and state and state.get("name") == username)


def go_next(state, best, pair1, pair2, pair3, pair4, pair5,
            request: gr.Request):
    if not _owned_state(state, request):
        return no_render({}, "⚠️ 登录身份与当前标注状态不一致，请重新加载")
    entry = apply_inputs(state, best, [pair1, pair2, pair3, pair4, pair5])
    half = len(state["methods"]) // 2
    if not is_complete(entry, half):
        return render(state, f"⚠️ 需选定最优结果及全部 {half} 组比较")
    if state["idx"] < len(state["images"]) - 1:
        state["idx"] += 1
        return render(state, "✅ 已保存")
    return render(state, "✅ 已保存（已是最后一张）")


def go_prev(state, best, pair1, pair2, pair3, pair4, pair5,
            request: gr.Request):
    if not _owned_state(state, request):
        return no_render({}, "⚠️ 登录身份与当前标注状态不一致，请重新加载")
    apply_inputs(state, best, [pair1, pair2, pair3, pair4, pair5])
    if state["idx"] > 0:
        state["idx"] -= 1
    return render(state, "✅ 已保存")


def select_best(state, index):
    if not state or not state.get("methods"):
        return UNSET, *best_button_updates(UNSET, 0)
    n = len(state["methods"])
    selected = f"res{index:02d}" if index <= n else UNSET
    return selected, *best_button_updates(selected, n)


def select_pair(state, pair_index, side):
    if not state or not state.get("methods"):
        return UNSET, gr.update(), gr.update()
    half = len(state["methods"]) // 2
    if pair_index >= half:
        return UNSET, gr.update(), gr.update()
    upper = f"res{pair_index + 1:02d}"
    lower = f"res{pair_index + 1 + half:02d}"
    selected = upper if side == "upper" else lower
    return (selected,
            gr.update(variant="primary" if selected == upper else "secondary"),
            gr.update(variant="primary" if selected == lower else "secondary"))


def make_best_selector(index):
    def _select(state):
        return select_best(state, index)
    return _select


def make_pair_selector(pair_index, side):
    def _select(state):
        return select_pair(state, pair_index, side)
    return _select


def verify_credentials(username, password):
    return ACCOUNT_STORE.verify(username, password)


def allowed_image_paths():
    roots = {os.path.realpath(DATASETS_ROOT), os.path.realpath(TMP)}
    for dataset in list_datasets():
        dataset_root = os.path.join(DATASETS_ROOT, dataset)
        roots.add(os.path.realpath(os.path.join(dataset_root, "input")))
        for method in methods_of(dataset):
            roots.add(os.path.realpath(
                os.path.join(dataset_root, "res", "imgs", method)))
    return sorted(path for path in roots if os.path.exists(path))


# ---------------- UI ----------------
ds_choices = list_datasets()
default_ds = "seahi_dataset_dev" if "seahi_dataset_dev" in ds_choices else (
    ds_choices[0] if ds_choices else None)

with gr.Blocks(title="UIE 多人质量标注") as demo:
    gr.Markdown("# 水下图像增强多人质量标注")
    state = gr.State({})
    best_selected = gr.State(UNSET)
    pair_selected = [gr.State(UNSET) for _ in range(MAX_PAIRS)]

    with gr.Row():
        name_in = gr.Dropdown(choices=[], interactive=False,
                              label="当前登录评测人员", scale=2)
        ds_in = gr.Dropdown(choices=ds_choices, value=default_ds,
                            label="数据集", scale=1)
        load_btn = gr.Button("开始 / 继续标注", variant="primary", scale=1)
        logout_btn = gr.Button("退出登录", link="/logout", scale=1)
    status = gr.Markdown("请先选择数据集并加载。")
    with gr.Row():
        prev_btn = gr.Button("← 上一张（自动保存）")
        next_btn = gr.Button("下一张（校验完整）→", variant="primary")
    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            raw_html = gr.HTML()
        with gr.Column(scale=3):
            grid = gr.HTML()
            gr.Markdown("### 任务2：相对质量比较（每组上下按钮选择）")
            pair_btns = []
            with gr.Row():
                for i in range(MAX_PAIRS):
                    with gr.Column(min_width=110):
                        gr.Markdown(f"**第 {i + 1} 组**")
                        upper_btn = gr.Button(f"res{i + 1:02d}", visible=False)
                        lower_btn = gr.Button(f"res{i + 1 + MAX_PAIRS:02d}",
                                              visible=False)
                        pair_btns.append((upper_btn, lower_btn))
            gr.Markdown("### 任务1：最优增强结果")
            gr.Markdown("点击整体视觉质量最优的结果，选中项会高亮。")
            best_btns = []
            for row in range(2):
                with gr.Row():
                    for col in range(5):
                        i = row * 5 + col + 1
                        best_btns.append(gr.Button(f"res{i:02d}", visible=False))

    flat_pair_btns = [button for pair in pair_btns for button in pair]
    outputs = ([state, status, raw_html, grid, best_selected] + pair_selected
               + best_btns + flat_pair_btns)
    demo.load(load_identity, inputs=None, outputs=[name_in])
    load_btn.click(go_load, inputs=[ds_in], outputs=outputs)
    next_btn.click(go_next, inputs=[state, best_selected] + pair_selected,
                   outputs=outputs)
    prev_btn.click(go_prev, inputs=[state, best_selected] + pair_selected,
                   outputs=outputs)

    for i, button in enumerate(best_btns, start=1):
        button.click(make_best_selector(i), inputs=[state],
                     outputs=[best_selected] + best_btns)
    for k, (upper_btn, lower_btn) in enumerate(pair_btns):
        upper_btn.click(make_pair_selector(k, "upper"), inputs=[state],
                        outputs=[pair_selected[k], upper_btn, lower_btn])
        lower_btn.click(make_pair_selector(k, "lower"), inputs=[state],
                        outputs=[pair_selected[k], upper_btn, lower_btn])


if __name__ == "__main__":
    if not ACCOUNT_STORE.has_users():
        raise SystemExit("尚未创建账号，请先运行 ./start_app.sh --add-user <用户名>")
    for report in initialize_all_mappings():
        print(f"[mapping] {report}")
    concurrency = int(os.environ.get("ANNOTATION_CONCURRENCY", "8"))
    demo.queue(default_concurrency_limit=concurrency).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7863")),
        allowed_paths=allowed_image_paths(),
        auth=verify_credentials,
        auth_message="请输入管理员分配的个人评测账号和密码。",
    )
