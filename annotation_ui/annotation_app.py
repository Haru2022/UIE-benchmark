"""二阶段人工补充标签质量评估 UI（最优质量选择 + 两两相对质量比较）。

布局（参考 image.png）：
- 顶部：评测人员选择（名单来自 annotators.json）/ 数据集 / 开始按钮
- 当前进度 i/N + 图片名称；上一张（自动保存）、下一张（校验完整）
- 左侧：原始图片；右侧：res01..resNN 候选网格（5 列，只显 res 标号不暴露方法名）
- 任务2：相对质量比较（候选前后两半配对 resK vs resK+half，每组上下按钮选相对更优）
- 任务1：最优增强结果（十个按钮点击选择）

数据来源：
- 数据集：uies_eval/datasets/<数据集>/
- 原始图片：input/
- 方法结果：res/imgs/<method>/

数据规范（与方案文档一致）：
- 结果存 annotation_ui/annotation_results/<数据集>/<name>_eval.json，断点续标
- 同一张图所有标注员的 method_mapping 一致：共享表 method_mappings/<数据集>.json
  固化（新图用确定性种子生成），用户 json 内仍各存一份（格式不变、自包含）
- 保存时 best 转真实方法名；comp 条目 "a-b" 表示 res{a} 相对质量优于 res{b}

运行：./start_app.sh  →  http://192.168.50.4:7861
     ./start_app.sh 7862 可换端口
"""
import json
import os
import random
import sys
from urllib.parse import quote

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path.insert(0, BASE)
from project_runtime import ANNOTATIONS_ROOT, configure_runtime

configure_runtime()

import gradio as gr
from PIL import Image, ImageDraw, ImageFont

UI_DIR = os.path.join(BASE, "annotation_ui")
DATASETS_ROOT = os.path.join(BASE, "uies_eval", "datasets")
ANN_DIR = os.path.join(UI_DIR, "annotation_results")
MAP_DIR = os.path.join(UI_DIR, "method_mappings")
ANNOTATORS_PATH = os.path.join(UI_DIR, "annotators.json")
TMP = os.path.join(ANNOTATIONS_ROOT, "annotation_ui")
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
UNSET = "未选择"
MAX_PAIRS = 5
MAX_RESULTS = MAX_PAIRS * 2


# ---------------- 数据 ----------------
def json_path(name, dataset):
    return os.path.join(ANN_DIR, dataset, f"{os.path.basename(name)}_eval.json")


def load_json(name, dataset):
    if os.path.exists(json_path(name, dataset)):
        with open(json_path(name, dataset), encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("label_volunteer_name", name)
        data.setdefault("label_info", [])
        return data
    return {"label_volunteer_name": name, "label_info": []}


def save_json(name, dataset, data):
    os.makedirs(os.path.join(ANN_DIR, dataset), exist_ok=True)
    p = json_path(name, dataset)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def load_annotators():
    """从 annotators.json 加载评测人员，兼容列表或 {"annotators": [...]}。"""
    if not os.path.exists(ANNOTATORS_PATH):
        return []
    with open(ANNOTATORS_PATH, encoding="utf-8") as f:
        payload = json.load(f)
    names = payload.get("annotators", []) if isinstance(payload, dict) else payload
    if not isinstance(names, list):
        raise ValueError(f"评测人员名单格式错误: {ANNOTATORS_PATH}")
    return sorted({str(name).strip() for name in names if str(name).strip()})


def save_annotators(names):
    """原子写入评测人员名单。"""
    tmp = ANNOTATORS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"annotators": sorted(set(names))}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, ANNOTATORS_PATH)


def register_annotator(name):
    """把下拉框中新输入的名字加入名单，供下次启动继续选择。"""
    names = load_annotators()
    if name not in names:
        names.append(name)
        save_annotators(names)


def existing_annotators():
    """保留原界面调用名称，选项改为从 JSON 加载。"""
    return load_annotators()


# ---------------- 共享 method_mapping（同一张图所有标注员一致） ----------------
def mapping_path(dataset):
    return os.path.join(MAP_DIR, f"{dataset}.json")


def load_mappings(dataset):
    if os.path.exists(mapping_path(dataset)):
        with open(mapping_path(dataset), encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_mappings(dataset, m):
    os.makedirs(MAP_DIR, exist_ok=True)
    p = mapping_path(dataset)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def methods_of(dataset):
    """读取 uies_eval/datasets/<dataset>/res/imgs 下的方法目录。"""
    result_root = os.path.join(DATASETS_ROOT, dataset, "res", "imgs")
    if not os.path.isdir(result_root):
        return []
    return sorted(m for m in os.listdir(result_root)
                  if os.path.isdir(os.path.join(result_root, m)))


def list_datasets():
    """读取 uies_eval/datasets 下的全部数据集目录。"""
    if not os.path.isdir(DATASETS_ROOT):
        return []
    return sorted(d for d in os.listdir(DATASETS_ROOT)
                  if os.path.isdir(os.path.join(DATASETS_ROOT, d)))


def list_by_stem(d):
    out = {}
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.lower().endswith(IMG_EXT):
                out[os.path.splitext(f)[0]] = os.path.join(d, f)
    return out


def get_entry(data, img_name):
    for e in data["label_info"]:
        if e["img_name"] == img_name:
            return e
    return None


def ensure_entry(state, img_name):
    data = state["data"]
    e = get_entry(data, img_name)
    if e is None:
        e = {"img_name": img_name}
        data["label_info"].append(e)
    if "method_mapping" not in e:
        ds = state["dataset"]
        shared = load_mappings(ds)
        if img_name in shared:
            e["method_mapping"] = shared[img_name]  # 沿用共享表，保证所有标注员一致
        else:
            ms = sorted(state["methods"])
            random.Random(f"{ds}:{img_name}").shuffle(ms)  # 确定性随机，谁生成都一样
            e["method_mapping"] = {m: f"res{i + 1:02d}" for i, m in enumerate(ms)}
            shared[img_name] = e["method_mapping"]
            save_mappings(ds, shared)
        save_json(state["name"], ds, data)  # 随机排序一旦初始化立即保存，之后固定
    return e


def is_complete(entry, n_pairs):
    return bool(entry and entry.get("best") and len(entry.get("comp", [])) == n_pairs)


def build_state(name, dataset):
    methods = methods_of(dataset)
    dataset_root = os.path.join(DATASETS_ROOT, dataset)
    result_root = os.path.join(dataset_root, "res", "imgs")
    cand = {m: list_by_stem(os.path.join(result_root, m)) for m in methods}
    raw_map = list_by_stem(os.path.join(dataset_root, "input"))
    stems = sorted(set(raw_map).intersection(*[set(v) for v in cand.values()])) if cand else []
    images = [os.path.basename(raw_map[s]) for s in stems]
    data = load_json(name, dataset)
    n_pairs = len(methods) // 2
    idx = 0
    for i, im in enumerate(images):
        if not is_complete(get_entry(data, im), n_pairs):
            idx = i
            break
    return {"name": name, "dataset": dataset, "methods": methods, "cand": cand,
            "raw": raw_map, "images": images, "idx": idx, "data": data}


# ---------------- 展示 ----------------
def label_copy(src, label):
    """把 res 标号叠加到图片副本上（不暴露真实方法名）"""
    os.makedirs(TMP, exist_ok=True)
    dst = os.path.join(TMP, f"{label}_{int(os.path.getmtime(src))}_{os.path.basename(src)}")
    if os.path.exists(dst):
        return dst
    try:
        img = Image.open(src).convert("RGB")
        d = ImageDraw.Draw(img)
        size = max(18, img.width // 12)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except Exception:
            font = ImageFont.load_default()
        pad = max(4, size // 3)
        bbox = d.textbbox((0, 0), label, font=font)
        d.rectangle([0, 0, bbox[2] - bbox[0] + 2 * pad, bbox[3] - bbox[1] + 2 * pad], fill=(0, 0, 0))
        d.text((pad, pad), label, fill=(255, 255, 0), font=font)
        img.save(dst)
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
    cells = "".join(_cell(label_copy(p, lb) if label_imgs else p, lb) for lb, p in items)
    cols = min(max(len(items), 1), cols)
    return (f'<div style="display:grid;grid-template-columns:repeat({cols},1fr);gap:8px;">'
            + cells + "</div>")


def best_button_updates(selected, n_results):
    """任务1按钮：恢复文字、显隐和选中高亮。"""
    updates = []
    for i in range(1, MAX_RESULTS + 1):
        label = f"res{i:02d}"
        updates.append(gr.update(
            value=label,
            visible=i <= n_results,
            variant="primary" if label == selected else "secondary",
        ))
    return updates


def pair_button_updates(selected_values, n_results):
    """任务2按钮：每组上方 resK、下方 resK+half，并恢复选中高亮。"""
    half = n_results // 2
    updates = []
    for k in range(MAX_PAIRS):
        if k < half:
            a, b = k + 1, k + 1 + half
            upper, lower = f"res{a:02d}", f"res{b:02d}"
            selected = selected_values[k] if k < len(selected_values) else UNSET
            updates.extend([
                gr.update(value=upper, visible=True,
                          variant="primary" if selected == upper else "secondary"),
                gr.update(value=lower, visible=True,
                          variant="primary" if selected == lower else "secondary"),
            ])
        else:
            updates.extend([
                gr.update(visible=False, variant="secondary"),
                gr.update(visible=False, variant="secondary"),
            ])
    return updates


# ---------------- 渲染/保存 ----------------
def render(state, msg=""):
    data, images, idx = state["data"], state["images"], state["idx"]
    cand, raw_map, methods = state["cand"], state["raw"], state["methods"]
    n = len(methods)
    half = n // 2
    img_name = images[idx]
    stem = os.path.splitext(img_name)[0]
    entry = ensure_entry(state, img_name)
    mapping = entry["method_mapping"]
    rev = {v: k for k, v in mapping.items()}
    res_labels = [f"res{i:02d}" for i in range(1, n + 1)]

    raw_html = grid_html([("原始图片", raw_map[stem])], cols=1, label_imgs=False)
    items = [(rl, cand[rev[rl]][stem]) for rl in res_labels if stem in cand[rev[rl]]]

    best_val = mapping.get(entry.get("best", ""), UNSET)
    comp = entry.get("comp", [])
    pair_values = []
    for k in range(MAX_PAIRS):
        if k < half:
            a, b = k + 1, k + 1 + half
            ra, rb = f"res{a:02d}", f"res{b:02d}"
            val = UNSET
            if f"{a}-{b}" in comp:
                val = ra
            elif f"{b}-{a}" in comp:
                val = rb
            pair_values.append(val)
        else:
            pair_values.append(UNSET)

    completed = sum(1 for im in images if is_complete(get_entry(data, im), half))
    status = (f"**{state['name']}** @ `{state['dataset']}`｜当前进度：**{idx + 1}/{len(images)}**"
              f"（已完成 {completed} 张）｜图片名称：`{img_name}`" + (f"　　{msg}" if msg else ""))
    return (state, status, raw_html, grid_html(items),
            best_val, *pair_values,
            *best_button_updates(best_val, n),
            *pair_button_updates(pair_values, n))


def no_render(state, msg):
    button_count = MAX_RESULTS + MAX_PAIRS * 2
    return (state, msg, "", "", UNSET, *[UNSET] * MAX_PAIRS,
            *[gr.update()] * button_count)


def apply_inputs(state, best_val, pair_vals):
    data, images, idx = state["data"], state["images"], state["idx"]
    half = len(state["methods"]) // 2
    e = ensure_entry(state, images[idx])
    rev = {v: k for k, v in e["method_mapping"].items()}
    if best_val and best_val != UNSET:
        e["best"] = rev[best_val]  # 保存真实方法名
    else:
        e.pop("best", None)
    comp = []
    for k in range(half):
        a, b = k + 1, k + 1 + half
        v = pair_vals[k] if k < len(pair_vals) else UNSET
        if v == f"res{a:02d}":
            comp.append(f"{a}-{b}")
        elif v == f"res{b:02d}":
            comp.append(f"{b}-{a}")
    e["comp"] = comp
    save_json(state["name"], state["dataset"], data)
    return e


def select_best(state, index):
    """记录任务1的按钮选择，并只高亮当前选择。"""
    if not state or not state.get("methods"):
        return UNSET, *best_button_updates(UNSET, 0)
    n = len(state["methods"])
    selected = f"res{index:02d}" if index <= n else UNSET
    return selected, *best_button_updates(selected, n)


def select_pair(state, pair_index, side):
    """记录任务2某组的上/下按钮选择，并更新该组高亮。"""
    if not state or not state.get("methods"):
        return UNSET, gr.update(), gr.update()
    half = len(state["methods"]) // 2
    if pair_index >= half:
        return UNSET, gr.update(), gr.update()
    a, b = pair_index + 1, pair_index + 1 + half
    upper, lower = f"res{a:02d}", f"res{b:02d}"
    selected = upper if side == "upper" else lower
    return (
        selected,
        gr.update(variant="primary" if selected == upper else "secondary"),
        gr.update(variant="primary" if selected == lower else "secondary"),
    )


def make_best_selector(index):
    def _select(state):
        return select_best(state, index)
    return _select


def make_pair_selector(pair_index, side):
    def _select(state):
        return select_pair(state, pair_index, side)
    return _select


# ---------------- 事件 ----------------
def go_load(name, dataset):
    name = (name or "").strip()
    if not name:
        return no_render({}, "⚠️ 请先选择或输入评测人员名字")
    state = build_state(name, dataset)
    if not state["images"]:
        return no_render(state, f"⚠️ `{dataset}` 下没有齐备的候选结果（需 input/ 与 res/imgs/<method>/ 中存在同名图片）")
    register_annotator(name)
    return render(state, "✅ 已加载进度")


def go_next(state, best, *pairs):
    if not state or not state.get("images"):
        return no_render(state, "⚠️ 请先加载")
    e = apply_inputs(state, best, list(pairs))
    half = len(state["methods"]) // 2
    if not is_complete(e, half):
        return render(state, f"⚠️ 本张尚未标完（需选定最优 + {half} 组比较全部选择），确认后才能标注下一张")
    if state["idx"] < len(state["images"]) - 1:
        state["idx"] += 1
        return render(state, "✅ 已保存")
    return render(state, "✅ 已保存（已是最后一张）")


def go_prev(state, best, *pairs):
    if not state or not state.get("images"):
        return no_render(state, "⚠️ 请先加载")
    apply_inputs(state, best, list(pairs))
    if state["idx"] > 0:
        state["idx"] -= 1
    return render(state, "✅ 已保存")


# ---------------- 界面 ----------------
ds_choices = list_datasets()
default_ds = "UIEB" if "UIEB" in ds_choices else (ds_choices or [None])[0]

with gr.Blocks(title="UIE 人工标注") as demo:
    gr.Markdown("# 水下图像增强人工质量标注")
    state = gr.State({})
    best_selected = gr.State(UNSET)
    pair_selected = [gr.State(UNSET) for _ in range(MAX_PAIRS)]
    with gr.Row():
        name_in = gr.Dropdown(choices=existing_annotators(), allow_custom_value=True,
                              label="评测人员选择（可选历史人员或输入新名字）", scale=2)
        ds_in = gr.Dropdown(choices=ds_choices, value=default_ds, label="数据集", scale=1)
        load_btn = gr.Button("开始 / 继续标注", variant="primary", scale=1)
    status = gr.Markdown("当前进度：-，图片名称：-")
    with gr.Row():
        prev_btn = gr.Button("← 上一张（自动保存）")
        next_btn = gr.Button("下一张（校验完整）→", variant="primary")
    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            raw_html = gr.HTML()
        with gr.Column(scale=3):
            grid = gr.HTML()
            gr.Markdown("### 任务2：相对质量比较（每组两张，选相对更优）")
            pair_btns = []
            with gr.Row():
                for i in range(MAX_PAIRS):
                    with gr.Column(min_width=110):
                        gr.Markdown(f"**第 {i + 1} 组**")
                        upper_btn = gr.Button(f"res{i + 1:02d}", visible=False)
                        lower_btn = gr.Button(f"res{i + 1 + MAX_PAIRS:02d}", visible=False)
                        pair_btns.append((upper_btn, lower_btn))
            gr.Markdown("### 任务1：最优增强结果")
            gr.Markdown("点击整体视觉质量最优的结果（选中项会高亮，保存时写入 JSON）")
            best_btns = []
            for row in range(2):
                with gr.Row():
                    for col in range(5):
                        i = row * 5 + col + 1
                        best_btns.append(gr.Button(f"res{i:02d}", visible=False))

    flat_pair_btns = [btn for pair in pair_btns for btn in pair]
    outs = ([state, status, raw_html, grid, best_selected] + pair_selected
            + best_btns + flat_pair_btns)
    load_btn.click(go_load, inputs=[name_in, ds_in], outputs=outs)
    next_btn.click(go_next, inputs=[state, best_selected] + pair_selected, outputs=outs)
    prev_btn.click(go_prev, inputs=[state, best_selected] + pair_selected, outputs=outs)

    for i, btn in enumerate(best_btns, start=1):
        btn.click(make_best_selector(i), inputs=[state],
                  outputs=[best_selected] + best_btns)
    for k, (upper_btn, lower_btn) in enumerate(pair_btns):
        upper_btn.click(make_pair_selector(k, "upper"), inputs=[state],
                        outputs=[pair_selected[k], upper_btn, lower_btn])
        lower_btn.click(make_pair_selector(k, "lower"), inputs=[state],
                        outputs=[pair_selected[k], upper_btn, lower_btn])


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7862")),
        allowed_paths=[DATASETS_ROOT, TMP, os.environ["GRADIO_TEMP_DIR"]],
    )
