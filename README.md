# UIE-benchmark

水下图像增强统一评测与人工标注。此仓库是精简的纯代码发布版，只保留四个实际使用的 Web UI 及其运行依赖。

| 入口 | 用途 | 默认端口 |
|---|---|---:|
| `uies_eval/start_app.sh` | 增强推理、指标计算、原图评测、结果对比 | 7859 |
| `annotation_ui/start_app.sh` | 单人标注：绝对质量与五组相对比较 | 7861 |
| `annotation_ui/multi_user/start_app.sh` | 带个人账号的原标注流程 | 7863 |
| `annotation_ui/multi_user_largescale/start_app.sh` | 场景内 best 与跨场景 A/B1/B2 两阶段标注 | 7864 |

GitHub **不保存任何模型权重、模型快照、tokenizer、图片、指标 CSV、标注记录、账号凭据或环境二进制**。相关目录中的 `.gitkeep` 仅用于让 Git 保留空目录。Python 网络结构、推理适配器和两份方法/指标注册表属于必要运行代码。

资源单独提供于 [Hugging Face 数据集](https://huggingface.co/datasets/HaruCloud9/uie-benchmark)。该数据集保持所有者原有的私有可见性，需要有访问权限的 HF 账号。模型、数据与代码分开发布；不能仅克隆代码就直接运行全部模型。

## 1. 系统与 Python 环境

参考系统为 Linux x86_64 / Ubuntu 22.04 / glibc 2.35。需要 Bash、`setsid`（util-linux）、`ss`（iproute2）；DejaVu 字体可选。增强推理与神经指标需要兼容的 NVIDIA GPU/驱动。

不分发 Conda/venv 环境。请先安装 Conda，并参考 [分环境 requirements 与 CUDA 注意事项](deployment/environments/README.md) 创建环境。各算法的 Python、Torch、CUDA 版本不同，不要把所有 requirements 合并到一个环境。

先创建四个 UI 共用的环境：

```bash
git clone https://github.com/Haru2022/UIE-benchmark.git
cd UIE-benchmark
conda create -y --prefix "$PWD/runtime/conda/envs/bench_ui" python=3.10.21
conda run --prefix "$PWD/runtime/conda/envs/bench_ui" python -m pip install \
  -r deployment/environments/requirements-bench_ui.txt
```

执行增强和指标时，还需依照环境说明创建 `hclr-net`、`pugan`、`semiuir`、`p2uie`、`sdarnet`、`faplus`、`cclnet`、`ssuie` 八个环境。RQUL 复用 `p2uie`；MMLE 只导入外部已有结果，不运行 MATLAB。

这些 requirements 是原环境的实际版本快照，不代表已在任意新设备完整重建验证。特别是老版 MMCV、Mamba/Causal-Conv1D 的 CUDA 扩展必须匹配目标系统、Torch 与 GPU；不要直接升级到最新版本假定结果等价。

## 2. 下载并恢复资源

只分发一个资源 ZIP：`UIE-benchmark-resources-20261201.zip`，以及对应的 `.sha256` 校验文件。

```bash
runtime/conda/envs/bench_ui/bin/hf auth login
runtime/conda/envs/bench_ui/bin/hf download HaruCloud9/uie-benchmark \
  UIE-benchmark-resources-20261201.zip \
  UIE-benchmark-resources-20261201.zip.sha256 \
  --repo-type dataset --local-dir runtime/downloads

runtime/conda/envs/bench_ui/bin/python deployment/restore_resources.py \
  runtime/downloads/UIE-benchmark-resources-20261201.zip
```

恢复工具会校验 ZIP SHA256（旁边有 `.sha256` 时）、逐文件 SHA256、声明清单与安全路径；不会覆盖源代码，不接受私钥/凭据/环境文件，不解压到其他数据集。已有相同资源会跳过；已有不同文件会先报错，确需替换时显式添加 `--overwrite`。只查看计划可添加 `--dry-run`。请在恢复完成后再启动各 UI。

ZIP 仅包含：

- `uies_eval/datasets/UIEB/`：原图、GT、十个方法已有增强结果、逐图指标和汇总；
- `uies_eval/datasets/seahi_dataset_dev/`：原图、十个方法已有结果和指标；
- 当前使用的增强/指标权重、所需基础模型与 tokenizer/config，以及 VGG/ResNet/PyIQA 的预训练权重缓存；
- 三个标注界面中属于上述两个数据集的正式标注、匿名映射、两阶段任务门控/循环配置和已有冻结 Task2 映射。

不包含其他数据集、历史废弃数据、`benchmark/`、安装日志、展示缓存、备份、环境包、SSH/HF 凭据或登录密码哈希。

历史冻结 Task2 映射必须与原标注一起保留，不可因为换设备而自动重算。`seahi_dataset_dev` 的旧 schema 3 继续使用其历史规则；新生成 schema 4 为 A 全 best、B1 仅锚点 best、B2 全 nonbest。UIEB 当前没有冻结 Task2 映射，恢复工具不会伪造或初始化它。

迁移后原有指标 CSV 可直接查看；指标缓存的来源/路径/脚本签名可能失效，下一次主动运行评测时可能需要重新计算，这不影响已经保存的分数。

## 3. 创建登录账号

资源包不带原密码或管理员密码哈希。新设备须分别为两个带登录的界面设置账号。用与旧标注文件一致的用户名即可续标，密码可以重新设置；请将命令中的 `YOUR_EXISTING_USERNAME` 替换为所需用户名。

```bash
bash annotation_ui/multi_user/start_app.sh --init-admin
bash annotation_ui/multi_user/start_app.sh --add-user YOUR_EXISTING_USERNAME

bash annotation_ui/multi_user_largescale/start_app.sh --init-admin
bash annotation_ui/multi_user_largescale/start_app.sh --add-user YOUR_EXISTING_USERNAME
```

两个账号库相互独立。单人标注界面的人员名单随资源包恢复，不使用登录密码。不要把 `private/`、密码文件或 SSH/HF token 加入 Git 或上传到数据集。

## 4. 启动

各命令分别在一个终端运行：

```bash
bash uies_eval/start_app.sh
bash annotation_ui/start_app.sh
bash annotation_ui/multi_user/start_app.sh
bash annotation_ui/multi_user_largescale/start_app.sh
```

默认端口见顶部表格。一般可在命令后传起始端口，端口占用时向后查找。评测和 largescale 界面还支持固定端口，例如：

```bash
bash uies_eval/start_app.sh --exact-port 7859
bash annotation_ui/multi_user_largescale/start_app.sh --exact-port 7879
```

终端 Ctrl+C/D 可结束相应界面。服务监听 `0.0.0.0`，本机使用 `http://127.0.0.1:<端口>`，其他设备使用服务器 IP。启动不再要求 `jx` 或 `hhc` 账户；项目路径可更换。可用 `BENCH_UI_PYTHON` 指定 UI 解释器，用 `UIE_ENV_ROOT` 指定九个环境的父目录（环境名保持不变）。

只有带登录的标注界面具备应用级账号控制；评测和单人标注界面没有完整访问控制。请只在可信内网/VPN 使用，或在前面配置 HTTPS 与认证反向代理，不要直接暴露公网。

## 验证与授权

纯代码测试使用合成数据，不需要真实图片或权重，例如：

```bash
runtime/conda/envs/bench_ui/bin/python -B -m unittest discover \
  -s uies_eval/tests -p test_metric_reuse.py -v
runtime/conda/envs/bench_ui/bin/python -B -m unittest discover \
  -s annotation_ui/multi_user_largescale/tests -p 'test_*.py' -v
```

发布时核对了源码依赖、路径移植、合成数据回归和模块导入；没有声称已在新 GPU 上完成全部方法的真实推理。资源恢复及环境创建后，应先做小样本实际验证。

各第三方方法和模型遵循各自原始授权，见 [第三方说明](THIRD_PARTY_NOTICES.md)。本仓库没有把第三方代码或权重统一重新授权为 MIT。
