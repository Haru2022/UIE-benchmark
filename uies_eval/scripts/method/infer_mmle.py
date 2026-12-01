"""MMLE placeholder adapter for the unified evaluation pipeline.

MMLE is MATLAB P-code and cannot run on this server. This adapter deliberately
produces no images; a zero exit status tells the orchestrator that the external
method placeholder was executed successfully.
"""
import os
import sys


def main():
    in_dir = os.environ.get("IN_DIR")
    out_dir = os.environ.get("OUT_DIR")
    if not in_dir or not out_dir:
        print("[infer_mmle] 需要环境变量 IN_DIR 和 OUT_DIR", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    print(
        "[infer_mmle] 占位执行完成：MMLE 需要通过外部结果映射或“已有结果”导入，"
        "本次未生成增强图片。",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
