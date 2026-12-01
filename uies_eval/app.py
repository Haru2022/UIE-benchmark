"""视觉增强统一评测基准 Web UI

浏览器可视化使用 uies_eval/scripts/unified_test.py：
- 选择数据集，勾选方法/指标，选 GPU，流式看日志，并从数据集 res/ 展示结果

启动：./start_app.sh
访问：启动脚本会打印实际端口（默认从 7859 开始）
"""
import hashlib
import os
import shutil
import subprocess
import sys
import time
from urllib.parse import quote

UIE_EVAL = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(UIE_EVAL)
sys.dont_write_bytecode = True
sys.path.insert(0, BASE)
from project_runtime import ANNOTATIONS_ROOT, configure_runtime

configure_runtime()

import gradio as gr
import pandas as pd

SCRIPTS = os.path.join(UIE_EVAL, "scripts")
UNIFIED_TEST = os.path.join(SCRIPTS, "unified_test.py")
ANNOT_TMP = os.path.join(ANNOTATIONS_ROOT, "bench_ui")
DATASETS_ROOT = os.path.join(UIE_EVAL, "datasets")
UI_PORT = int(os.environ.get("UI_PORT", "7859"))

# 增强方法/指标可扩展：methods.json 显式配置 + 自动扫描 scripts/method/infer_*.py，
# 新增方法只需放入 method/infer_<名字>.py（或在 method/methods.json 加一条配置），重启 UI 即出现
sys.path.insert(0, SCRIPTS)
from unified_test import discover_models, discover_metrics

METHODS = sorted(discover_models()[0])
METRICS_ALL = discover_metrics()
DEFAULT_METRICS = [
    name for name in
    ["uiqm", "uciqe", "uranker", "musiq", "paq2piq", "twicemix", "edanet"]
    if name in METRICS_ALL
]
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
ANNOT_MODES = ["图片外标题", "图片内标注"]


# ---------------- 数据集 ----------------
def list_dataset_names():
    """uies_eval/datasets/ 下含 input/ 的数据集，自动出现"""
    if not os.path.isdir(DATASETS_ROOT):
        return []
    return sorted(d for d in os.listdir(DATASETS_ROOT)
                  if os.path.isdir(os.path.join(DATASETS_ROOT, d, "input")))


# ---------------- GPU 状态 ----------------
def gpu_status():
    """返回 [(idx, mem_used_MiB, util%)]"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        rows = []
        for line in out.strip().splitlines():
            i, m, u = [x.strip() for x in line.split(",")]
            rows.append((int(i), int(m), int(u)))
        return rows
    except Exception:
        return []


def gpu_choices():
    ch = []
    for i, m, u in gpu_status():
        tag = "空闲" if (m < 1000 and u == 0) else "忙"
        ch.append(f"{i} ({tag}: {m}MiB, {u}%)")
    return ch


def gpu_table_md():
    rows = gpu_status()
    if not rows:
        return "nvidia-smi 查询失败"
    lines = ["| GPU | 显存占用 | 利用率 | 状态 |", "|---|---|---|---|"]
    for i, m, u in rows:
        tag = "✅ 空闲" if (m < 1000 and u == 0) else "⚠️ 忙"
        lines.append(f"| {i} | {m} MiB | {u}% | {tag} |")
    return "\n".join(lines)


def default_gpu_choice():
    for i, m, u in gpu_status():
        if m < 1000 and u == 0:
            return f"{i} (空闲: {m}MiB, {u}%)"
    ch = gpu_choices()
    return ch[0] if ch else None


# ---------------- 工具函数 ----------------
def cleanup_old_annotations():
    if not os.path.isdir(ANNOT_TMP):
        return
    now = time.time()
    for name in os.listdir(ANNOT_TMP):
        path = os.path.join(ANNOT_TMP, name)
        if now - os.path.getmtime(path) > 86400:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                try:
                    os.remove(path)
                except OSError:
                    pass


def resolve_dataset_dir(value):
    """把数据集名称或数据集绝对路径统一解析为 datasets/<数据集>/。"""
    if value and os.path.isdir(os.path.join(value, "input")):
        return value
    return os.path.join(DATASETS_ROOT, value or "")


def read_csv_df(path):
    df = pd.read_csv(path, dtype=str).fillna("")
    return gr.update(value=df)


def run_images(dataset):
    """从 dataset/input 和 dataset/res/imgs 返回 {方法: {图片stem: 路径}}。"""
    dataset_dir = resolve_dataset_dir(dataset)
    out = {"原图": {}}
    in_dir = os.path.join(dataset_dir, "input")
    if os.path.isdir(in_dir):
        for f in os.listdir(in_dir):
            if f.lower().endswith(IMG_EXT):
                out["原图"][os.path.splitext(f)[0]] = os.path.join(in_dir, f)
    enh_root = os.path.join(dataset_dir, "res", "imgs")
    if os.path.isdir(enh_root):
        for m in sorted(os.listdir(enh_root)):
            md = os.path.join(enh_root, m)
            if not os.path.isdir(md):
                continue
            out[m] = {}
            for f in os.listdir(md):
                if f.lower().endswith(IMG_EXT):
                    out[m][os.path.splitext(f)[0]] = os.path.join(md, f)
    return out


def compare_choices(run_dir):
    imgs = run_images(run_dir)
    stems = sorted(set().union(*[set(v) for v in imgs.values()])) if imgs else []
    return stems, imgs


def square_copy(src, size=512):
    """生成统一尺寸的 PNG 预览副本，不修改源文件；失败返回原图。"""
    try:
        from PIL import Image
        os.makedirs(ANNOT_TMP, exist_ok=True)
        stat = os.stat(src)
        identity = f"{os.path.abspath(src)}\0{stat.st_mtime_ns}\0{stat.st_size}"
        key = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
        dst = os.path.join(ANNOT_TMP, f"square{size}_{key}.png")
        if os.path.exists(dst):
            return dst
        with Image.open(src) as img:
            img.convert("RGB").resize((size, size), Image.LANCZOS).save(dst)
        return dst
    except Exception:
        return src


def annotate_image(src, label):
    """把方法名叠加到图片上（PIL 绘制），返回标注副本路径；失败则返回原图。
    标注文字只用 ASCII（默认字体不支持中文），"原图" 显示为 original。"""
    os.makedirs(ANNOT_TMP, exist_ok=True)
    dst = os.path.join(ANNOT_TMP, f"{label}_{int(os.path.getmtime(src))}_{os.path.basename(src)}")
    if os.path.exists(dst):
        return dst
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.open(src).convert("RGB")
        d = ImageDraw.Draw(img)
        size = max(16, img.width // 14)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except Exception:
            font = ImageFont.load_default()
        pad = max(4, size // 3)
        bbox = d.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill=(0, 0, 0))
        d.text((pad, pad), label, fill=(255, 255, 0), font=font)
        img.save(dst)
        return dst
    except Exception:
        return src


def versioned_file_url(path):
    """生成带文件版本的 Gradio URL，避免同名结果图被浏览器缓存。"""
    try:
        stat = os.stat(path)
        version = f"{stat.st_mtime_ns}-{stat.st_size}"
    except OSError:
        version = str(time.time_ns())
    return f"/gradio_api/file={quote(path)}?v={version}"


def build_compare_html(imgs, stem, mode="图片外标题"):
    """一个界面并排展示：原图 | 各方法增强结果（大图网格）。
    mode=图片外标题：图片下方 HTML 标题；mode=图片内标注：文字直接叠加在图片上。"""
    items = []
    if stem in imgs.get("原图", {}):
        items.append(("原图", imgs["原图"][stem]))
    for m in sorted(imgs):
        if m != "原图" and stem in imgs[m]:
            items.append((m, imgs[m][stem]))
    if not items:
        return "<p style='color:#888'>该图片没有可对比的结果</p>"
    cells = []
    for label, path in items:
        preview = square_copy(path)
        if mode == "图片内标注":
            disp = annotate_image(preview, "original" if label == "原图" else label)
            cap = ""
        else:
            disp = preview
            cap = (f'<div style="text-align:center;font-weight:600;padding:6px;'
                   f'background:#f6f6f6;">{label}</div>')
        url = versioned_file_url(disp)
        original_url = versioned_file_url(path)
        cells.append(
            '<div style="border:1px solid #ddd;border-radius:6px;overflow:hidden;">'
            f'<a href="{original_url}" target="_blank">'
            f'<img src="{url}" style="width:100%;display:block;" loading="lazy"></a>{cap}</div>'
        )
    cols = min(len(items), 4)
    return (f'<div style="display:grid;grid-template-columns:repeat({cols},1fr);gap:10px;">'
            + "".join(cells) + "</div>")


def model_choices(dataset):
    """从 res/imgs 和 res/metrics/summary.csv 汇总可展示的方法。"""
    dataset_dir = resolve_dataset_dir(dataset)
    models = set()
    imgs_root = os.path.join(dataset_dir, "res", "imgs")
    if os.path.isdir(imgs_root):
        models.update(
            name for name in os.listdir(imgs_root)
            if os.path.isdir(os.path.join(imgs_root, name))
        )
    summary_path = os.path.join(dataset_dir, "res", "metrics", "summary.csv")
    if os.path.isfile(summary_path):
        summary_df = pd.read_csv(summary_path, dtype=str).fillna("")
        if "model" in summary_df:
            models.update(summary_df["model"].tolist())
    return sorted(model for model in models if model)


def load_dataset_results(dataset, mode="图片外标题"):
    """从 datasets/<数据集>/res/ 加载汇总、逐图选项和图片对比。"""
    dataset_dir = resolve_dataset_dir(dataset)
    summary_path = os.path.join(dataset_dir, "res", "metrics", "summary.csv")
    summary = (read_csv_df(summary_path) if os.path.isfile(summary_path)
               else gr.update(value=None))
    models = model_choices(dataset_dir)
    stems, imgs = compare_choices(dataset_dir)
    html = build_compare_html(imgs, stems[0], mode) if stems else ""
    return (
        summary,
        gr.update(choices=models, value=models[0] if models else None),
        gr.update(choices=stems, value=stems[0] if stems else None),
        html,
        dataset_dir,
    )


def load_model_csv(dataset, model):
    """把 res/metrics/<指标>.csv 动态转成所选方法的 image × metric 表。"""
    if not dataset or not model:
        return gr.update(value=None)
    metrics_dir = os.path.join(resolve_dataset_dir(dataset), "res", "metrics")
    merged = None
    for metric in METRICS_ALL:
        path = os.path.join(metrics_dir, f"{metric}.csv")
        if not os.path.isfile(path):
            continue
        frame = pd.read_csv(path, dtype=str).fillna("")
        if "image" not in frame or model not in frame:
            continue
        values = frame[["image", model]].rename(columns={model: metric})
        merged = values if merged is None else merged.merge(values, on="image", how="outer")
    if merged is None:
        return gr.update(value=None)
    details = merged[merged["image"] != "MEAN"].sort_values("image")
    mean = merged[merged["image"] == "MEAN"]
    return gr.update(value=pd.concat([details, mean], ignore_index=True).fillna(""))


# ---------------- 运行评测 ----------------
def run_benchmark(ds_sel, methods, use_existing, external_results, metrics,
                  metric_size, input_size, gpu_sel, force_run, annot,
                  evaluate_original=True, reuse_metrics=True):
    log_lines = []
    methods = methods or []

    def emit(msg):
        log_lines.append(msg)
        return "\n".join(log_lines)

    if not ds_sel:
        yield emit("[UI] 错误：请选择数据集"), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return
    if not methods and not evaluate_original:
        yield emit("[UI] 错误：请选择增强方法或勾选“评测原始图片”"), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return
    if not metrics:
        yield emit("[UI] 错误：请至少选择一个指标"), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return

    try:
        gpu_id = int(str(gpu_sel).split()[0])
    except Exception:
        yield emit("[UI] 错误：未选择 GPU"), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return
    st = {i: (m, u) for i, m, u in gpu_status()}
    if gpu_id in st:
        m, u = st[gpu_id]
        if (m >= 1000 or u > 0) and not force_run:
            yield emit(f"[UI] 警告：GPU {gpu_id} 当前忙（{m}MiB, {u}%）。"
                       f"如确认要共用，请勾选「GPU 忙碌仍运行」后重新提交。"), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            return

    cmd = [sys.executable, UNIFIED_TEST,
           "--dataset", ds_sel,
           "--methods", ",".join(methods),
           "--metrics", ",".join(metrics),
           "--metric_size", str(int(metric_size)),
           "--input_size", str(int(input_size)),
           "--gpu", str(gpu_id),
           "--evaluate_original" if evaluate_original else "--no_evaluate_original",
           "--reuse_metrics" if reuse_metrics else "--no_reuse_metrics"]
    if use_existing:
        cmd += ["--use_existing"]
    if external_results and external_results.strip():
        cmd += ["--external_results", external_results.strip()]
    emit(f"[UI] 执行: {' '.join(cmd)}")
    yield log_lines and emit(""), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

    proc = subprocess.Popen(cmd, cwd=SCRIPTS, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        log_lines.append(line.rstrip())
        yield "\n".join(log_lines), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    proc.wait()
    emit(f"[UI] 进程退出码: {proc.returncode}")
    if proc.returncode != 0:
        yield "\n".join(log_lines), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return

    summary, model_upd, stem_upd, html, dataset_dir = load_dataset_results(
        ds_sel, annot
    )
    emit(f"[UI] 完成，结果目录: {os.path.join(dataset_dir, 'res')}")
    yield "\n".join(log_lines), summary, model_upd, stem_upd, html, dataset_dir


# ---------------- 界面 ----------------
cleanup_old_annotations()

with gr.Blocks(title="视觉增强统一评测基准") as demo:
    gr.Markdown("# 水下视觉增强统一评测基准\n"
                "可视化调用 `uies_eval/scripts/unified_test.py`（9 模型 × 9 指标）")
    run_state = gr.State("")

    with gr.Tab("运行评测"):
        with gr.Row():
            with gr.Column(scale=1):
                ds_sel = gr.Dropdown(choices=list_dataset_names(), value=None,
                                     label="数据集（uies_eval/datasets/ 自动检测）")
                methods = gr.CheckboxGroup(METHODS,
                                           value=["sdarnet"],
                                           label="增强方法（自动检测；external 方法无结果时执行空占位）")
                use_existing = gr.Checkbox(value=False,
                                           label="已有结果：优先用数据集 res/imgs/<方法>/ 直接评估"
                                                 "（缺数据的方法会自动回退为现场增强并提示）")
                external_results = gr.Textbox(
                    label="外部结果映射（可选）：如 mmle:/path1;cclnet:/path2 → "
                          "图片复制到 uies_eval/methods/<方法>/res/imgs/<数据集>/ 并用于评估；"
                          "勾选“已有结果”时 external 方法优先读取该目录，无图片则读取数据集 res/imgs/<方法>/；"
                          "未勾选且未填写映射时执行占位 infer",
                    placeholder="mmle:/path/to/mmle_out/UIEB")
                metrics = gr.CheckboxGroup(METRICS_ALL, value=DEFAULT_METRICS,
                                           label="评测指标（psnr/ssim 需要 GT；数据集模式自动取 GT/）")
                evaluate_original = gr.Checkbox(
                    value=True, label="评测原始图片",
                    info="将原图作为 original 计算指标；不选择增强方法时可仅评测原图。")
                reuse_metrics = gr.Checkbox(
                    value=True, label="复用已有指标",
                    info="按指标 × 方法（含 original 原图）复用完整数据，缺失项补算；"
                         "取消勾选将重算当前选择。")
                with gr.Row():
                    metric_size = gr.Number(value=256, precision=0, label="metric_size 指标计算尺寸（0=原始）")
                    input_size = gr.Number(value=512, precision=0, label="input_size 模型输入尺寸（0=原始，ssuie 固定 256）")
                with gr.Row():
                    gpu_sel = gr.Dropdown(choices=gpu_choices(), value=default_gpu_choice(),
                                          label="GPU（点击右侧按钮刷新）")
                    refresh_gpu = gr.Button("刷新 GPU 状态", size="sm")
                force_run = gr.Checkbox(value=False, label="GPU 忙碌仍运行（确认无冲突时勾选）")
                gpu_md = gr.Markdown(gpu_table_md())
                run_btn = gr.Button("开始评测", variant="primary")
            with gr.Column(scale=2):
                log_box = gr.Textbox(label="运行日志", lines=18, max_lines=30, interactive=False)
                gr.Markdown("### 汇总（模型 × 指标 MEAN）")
                summary_df = gr.Dataframe(interactive=False)
                gr.Markdown("### 逐图指标")
                model_sel = gr.Dropdown(label="选择模型查看逐图指标", choices=[])
                model_df = gr.Dataframe(interactive=False)
                gr.Markdown("### 图片对比（预览统一 512×512，点击查看实际尺寸图片）")
                with gr.Row():
                    img_sel = gr.Dropdown(label="选择图片", choices=[])
                    annot = gr.Radio(ANNOT_MODES, value=ANNOT_MODES[0], label="标注方式")
                compare_html = gr.HTML()

    # ---- 事件绑定 ----
    refresh_gpu.click(lambda: (gr.update(choices=gpu_choices()), gpu_table_md()),
                      outputs=[gpu_sel, gpu_md])

    ds_sel.change(
        load_dataset_results,
        inputs=[ds_sel, annot],
        outputs=[summary_df, model_sel, img_sel, compare_html, run_state],
    )
    run_btn.click(
        run_benchmark,
        inputs=[ds_sel, methods, use_existing, external_results, metrics,
                metric_size, input_size, gpu_sel, force_run, annot,
                evaluate_original, reuse_metrics],
        outputs=[log_box, summary_df, model_sel, img_sel, compare_html, run_state],
    )
    model_sel.change(load_model_csv, inputs=[ds_sel, model_sel], outputs=model_df)

    def _compare(dataset, stem, mode):
        return build_compare_html(run_images(dataset), stem, mode) if dataset and stem else ""

    img_sel.change(_compare, inputs=[ds_sel, img_sel, annot], outputs=compare_html)
    annot.change(_compare, inputs=[ds_sel, img_sel, annot], outputs=compare_html)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0", server_port=UI_PORT,
        allowed_paths=[DATASETS_ROOT, ANNOT_TMP, os.environ["GRADIO_TEMP_DIR"]],
    )
