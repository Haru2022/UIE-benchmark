"""CCL-Net 推理驱动（兼容统一测试接口）

从环境变量 IN_DIR / OUT_DIR / GPU_ID 获取输入输出路径，IN_SIZE 控制输入分辨率：
- IN_SIZE>0：动态搭建 ccl_root/_custom_<pid>/test/raw，放入缩放副本（CCL-Net 的
  --image_height/width 是死参数，只能靠暂存缩放图控制输入分辨率）
- IN_SIZE=0：TIFF/WebP 等底层加载器不支持的后缀先转 PNG，保持原始尺寸；
  其余已知数据集直接映射到 ccl_root 下已组织好的目录，自定义目录用软链
用后自动清理 staging。调用 test.py 推理，最后将结果 PNG 收集到 OUT_DIR。
"""
import glob
import os
import shutil
import subprocess
import sys

METHOD_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(METHOD_DIR)
UE = os.path.dirname(SCRIPTS)
CCLNET_DIR = os.path.join(UE, "methods", "CCL-Net")
CCL_ROOT = os.path.join(CCLNET_DIR, "ccl_root")
CCL_OUT = os.path.join(UE, ".runtime", "ccl_out")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
# CCL-Net 底层加载器只识别这些大小写形式，其余常用后缀需转为 PNG。
NATIVE_EXTS = (".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG", ".bmp", ".BMP")


def detect_ds_name(in_dir):
    """从 IN_DIR 路径推断数据集名（uieb90 / lsui400 / euvp_eval），匹配不到返回 None"""
    # 优先精确匹配
    in_dir = os.path.normpath(in_dir)
    for ds in ("uieb90", "lsui400", "euvp_eval"):
        if ds in in_dir:
            return ds
    # 回退：检查 ccl_root 下哪个数据集的 raw 目录与 in_dir 图片数一致
    in_imgs = [f for f in os.listdir(in_dir) if f.lower().endswith(IMAGE_EXTS)]
    n = len(in_imgs)
    for ds in os.listdir(CCL_ROOT):
        if ds.startswith("_"):
            continue  # 跳过 _custom_* 临时目录
        raw_dir = os.path.join(CCL_ROOT, ds, "test", "raw")
        if os.path.isdir(raw_dir):
            raw_imgs = [f for f in os.listdir(raw_dir) if f.lower().endswith(IMAGE_EXTS)]
            if len(raw_imgs) == n:
                return ds
    return None


def prepare_dataroot(in_dir, in_size=0):
    """返回 (dataroot, staging_dir)。
    in_size>0：动态搭建 staging/test/raw，放入 IN_DIR 图片的 in_size×in_size 缩放副本；
    in_size=0：底层不支持的后缀转 PNG，保持尺寸；否则已知数据集用现成目录，
    自定义目录用软链。
    用后需清理 staging_dir。"""
    needs_conversion = any(
        f.lower().endswith(IMAGE_EXTS) and not f.endswith(NATIVE_EXTS)
        for f in os.listdir(in_dir)
    )
    if in_size > 0 or needs_conversion:
        from PIL import Image
        staging = os.path.join(CCL_ROOT, f"_custom_{os.getpid()}")
        raw_dir = os.path.join(staging, "test", "raw")
        os.makedirs(raw_dir, exist_ok=True)
        n = 0
        for f in sorted(os.listdir(in_dir)):
            if not f.lower().endswith(IMAGE_EXTS):
                continue
            img = Image.open(os.path.join(in_dir, f)).convert("RGB")
            if in_size > 0:
                img = img.resize((in_size, in_size), Image.LANCZOS)
            img.save(os.path.join(raw_dir, os.path.splitext(f)[0] + ".png"))
            n += 1
        action = f"输入缩放到 {in_size}x{in_size}" if in_size > 0 else "输入转 PNG（保持原始尺寸）"
        print(f"    CCL-Net {action}（{n} 张），dataroot: {staging}", flush=True)
        return staging, staging
    ds_name = detect_ds_name(in_dir)
    if ds_name:
        dataroot = os.path.join(CCL_ROOT, ds_name)
        print(f"    CCL-Net 数据集: {ds_name} (dataroot={dataroot})", flush=True)
        return dataroot, None
    staging = os.path.join(CCL_ROOT, f"_custom_{os.getpid()}")
    raw_link = os.path.join(staging, "test", "raw")
    os.makedirs(os.path.dirname(raw_link), exist_ok=True)
    os.symlink(os.path.abspath(in_dir), raw_link)
    print(f"    CCL-Net 自定义输入目录，动态 dataroot: {staging} (raw -> {in_dir})", flush=True)
    return staging, staging


def main():
    in_dir = os.environ.get("IN_DIR")
    out_dir = os.environ.get("OUT_DIR")
    gpu = os.environ.get("GPU_ID", "0")

    if not in_dir or not out_dir:
        print("[infer_cclnet2] 需要环境变量 IN_DIR 和 OUT_DIR", file=sys.stderr)
        sys.exit(1)

    dataroot, staging = prepare_dataroot(in_dir, int(os.environ.get("IN_SIZE", "0")))

    # 清理旧输出
    if os.path.exists(CCL_OUT):
        shutil.rmtree(CCL_OUT, ignore_errors=True)

    cmd = [
        sys.executable, "test.py",
        "--dataroot", dataroot,
        "--model", "HRNet",
        "--image_height", "512",
        "--image_width", "512",
        "--num_test", "100000",
        "--results_dir", CCL_OUT,
        "--name", "experiment_name",
        "--phase", "test",
    ]

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    try:
        r = subprocess.run(cmd, cwd=CCLNET_DIR, env=env)
    finally:
        if staging:
            shutil.rmtree(staging, ignore_errors=True)
    if r.returncode != 0:
        print(f"    [CCL-Net] test.py 返回码 {r.returncode}", file=sys.stderr)
        sys.exit(1)

    # 收集输出 PNG 到 OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for pattern in [os.path.join(CCL_OUT, "**", "*.png"), os.path.join(CCL_OUT, "**", "*.jpg"),
                    os.path.join(CCL_OUT, "*.png"), os.path.join(CCL_OUT, "*.jpg")]:
        for f in glob.glob(pattern, recursive=True):
            dst = os.path.join(out_dir, os.path.basename(f))
            shutil.move(f, dst)
            count += 1
    print(f"    CCL-Net 输出 {count} 张", flush=True)


if __name__ == "__main__":
    main()
