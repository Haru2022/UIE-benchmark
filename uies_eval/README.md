# 统一增强评测 UI

入口：`bash uies_eval/start_app.sh`，默认端口 7859。安装环境、恢复独立资源 ZIP 的步骤见仓库根 README。

界面支持数据集选择、十个增强方法、已有结果导入、九种质量指标、原图评分、完整指标复用和图片对比。无 GT 时跳过 PSNR/SSIM。MMLE 只读取外部结果，不在此服务执行 MATLAB。

原图和结果按文件名 stem 对齐：`input/a.jpg` 与 `res/imgs/<method>/a.png` 代表同一场景；同一输入目录不能有重复 stem。数据和模型均不在 GitHub，须先恢复资源。

“已有结果”控制复用增强图片；“复用已有指标”控制按指标×方法跳过完整且兼容的分数，两者独立。原图以 `original` 进入指标矩阵和汇总。新推理或外部导入会重评该方法；关闭原图评测不会删除历史分数。

常用 CLI：

```bash
runtime/conda/envs/bench_ui/bin/python uies_eval/scripts/unified_test.py \
  --dataset UIEB --methods sdarnet,ssuie --metrics uiqm,uciqe \
  --use_existing --gpu 0
```

默认评测原图并复用完整兼容指标；`--no_evaluate_original` 关闭原图，`--no_reuse_metrics` 强制重算当前选择。`--methods ''` 可仅评原图。`--metric_size=256` 用于支持该参数的指标；原图和引入的已有图片按 `--pred_size=256` 预处理，0 表示保留尺寸；不同神经指标还可能有自己的内部尺寸规则。

新增方法在 `scripts/method/methods.json` 和 `infer_<name>.py` 注册；新增指标在 `scripts/metric/metrics.json` 和相应 adapter 注册。模型权重继续通过独立资源包提供，不提交 Git。
