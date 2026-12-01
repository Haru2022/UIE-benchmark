# 分环境依赖与新设备创建说明

本次发布只提供 requirements 与版本元数据，不提供或上传 Conda 环境目录、环境压缩包、Python 解释器或已编译的环境二进制文件。模型权重和数据由单独的资源 ZIP 提供。

每个 `requirements-<name>.txt` 来自当前环境实际安装的 Python distribution 元数据，使用纯 `包名==版本`，没有本机前缀、本地 wheel 地址、个人路径或访问令牌。文件中的额外下载源仅为公开的 PyTorch/OpenMMLab 官方源。Python 与 CUDA 版本见下表；仓库不包含任何环境二进制。

这些是现有环境的真实版本快照，不等于在任意设备上已经重新解析、下载和验证过的通用锁文件。旧版本可能没有目标平台 wheel，某些发行版本可能不在默认 PyPI，历史环境也可能有依赖元数据冲突；不可为让安装通过而不加区分地升级所有 Torch、NumPy 或 CUDA 包。下面的命令是新设备创建步骤，本次发布过程没有在原有环境中执行 install/update/remove。

## 环境对应关系

| 环境 | Python | Torch | Torch CUDA | 用途 |
|---|---|---|---|---|
| bench_ui | 3.10.21 | 不需要 | 不需要 | 四个 Web UI、账号管理 |
| hclr-net | 3.8.20 | 1.12.0+cu116 | 11.6 | HCLR-Net |
| pugan | 3.6.13 | 1.8.2+cu111 | 11.1 | PUGAN |
| semiuir | 3.8.20 | 1.8.1+cu111 | 11.1 | Semi-UIR、PSNR/SSIM/UIQM/UCIQE、URanker |
| p2uie | 3.10.21 | 2.2.0+cu121 | 12.1 | P2-UIE、RQUL、MUSIQ、PAQ2PIQ |
| sdarnet | 3.9.25 | 2.4.0+cu121 | 12.1 | SDAR-Net |
| faplus | 3.8.20 | 1.12.1+cu113 | 11.3 | FiveAPlus |
| cclnet | 3.8.20 | 2.0.0+cu118 | 11.8 | CCL-Net、TwiceMix、EDANet |
| ssuie | 3.10.21 | 2.1.2+cu118 | 11.8 | SS-UIE，含 Mamba/Causal-Conv1D CUDA 扩展 |

原系统为 Linux x86_64、Ubuntu 22.04.4、glibc 2.35。优先在相同架构和兼容系统上重建。不同环境的 Torch/CUDA 互不相同，不要把九份 requirements 合并进一个环境。CUDA wheel 中的运行库不等同于系统 NVIDIA 驱动；目标设备仍需兼容的驱动。编译扩展时还需要匹配的 CUDA Toolkit、`nvcc` 和 C/C++ 编译器；新 GPU 架构可能无法使用这些旧 Torch/扩展组合。

## 先创建 UI 环境

在新设备克隆后的仓库根目录执行；需要事先安装 Conda。环境路径与四个启动脚本的默认约定一致：

```bash
INSTALL_PROJECT_ROOT="$(pwd)"
INSTALL_ENV_ROOT="${INSTALL_PROJECT_ROOT}/runtime/conda/envs"
conda create -y --prefix "${INSTALL_ENV_ROOT}/bench_ui" python=3.10.21
conda run --prefix "${INSTALL_ENV_ROOT}/bench_ui" python -m pip install \
  -r deployment/environments/requirements-bench_ui.txt
conda run --prefix "${INSTALL_ENV_ROOT}/bench_ui" python -c \
  'import gradio,PIL,pandas,ssl; print(gradio.__version__,PIL.__version__,pandas.__version__,ssl.OPENSSL_VERSION)'
```

主 UI 锁定为 `gradio==6.26.0`、`pillow==12.3.0`、`pandas==2.3.3`。如果软件源暂不提供完全相同 Python patch，使用其他 patch 并不构成已经验证的完全复现；至少保持对应 Python major/minor，并在目标设备重新验收。

其余普通推理环境分别创建，例如 HCLR：

```bash
conda create -y --prefix "${INSTALL_ENV_ROOT}/hclr-net" python=3.8.20
conda run --prefix "${INSTALL_ENV_ROOT}/hclr-net" python -m pip install \
  -r deployment/environments/requirements-hclr-net.txt
```

其他环境使用表中 Python 和对应 requirements；PUGAN、Semi-UIR、SS-UIE 先阅读以下特殊步骤。每个环境安装后执行 `python -m pip check`，检查实际依赖冲突，不要直接忽略错误。四个 UI 的启动命令保持：

```bash
bash uies_eval/start_app.sh
bash annotation_ui/start_app.sh
bash annotation_ui/multi_user/start_app.sh
bash annotation_ui/multi_user_largescale/start_app.sh
```

账号初始化、模型/数据恢复和服务端口请参见仓库主部署说明。

## PUGAN：PyTorch 1.8.2 LTS

必须单独保留 Python 3.6 环境，不能用主 UI 的 Python 3.10 安装这组 wheel。PyTorch 官方的 1.8.2 LTS 只支持 Python 3.8 及以下，不能把普通 stable index 当作 LTS 下载地址。requirements 已配置官方 LTS CUDA 11.1 源；必要时先单独安装框架，再安装完整快照：

```bash
conda create -y --prefix "${INSTALL_ENV_ROOT}/pugan" python=3.6.13
conda run --prefix "${INSTALL_ENV_ROOT}/pugan" python -m pip install \
  'torch==1.8.2+cu111' 'torchvision==0.9.2+cu111' \
  --extra-index-url https://download.pytorch.org/whl/lts/1.8/cu111
conda run --prefix "${INSTALL_ENV_ROOT}/pugan" python -m pip install \
  -r deployment/environments/requirements-pugan.txt
```

Python 3.6 已是旧版本；源站 wheel、TLS 与系统兼容性需要在目标设备验证。版本和下载源依据 [PyTorch 历史版本官方说明](https://pytorch.org/get-started/previous-versions/)。

## Semi-UIR：先 Torch，再 MMCV CUDA wheel

当前是 `torch==1.8.1+cu111`、`torchvision==0.9.1+cu111`、`mmcv-full==1.6.2`。requirements 同时列出 PyTorch 历史 wheel 和 OpenMMLab 的 CUDA 11.1 / Torch 1.8.0 wheel 索引。MMCV 官方说明 1.x.0 构建的 wheel 通常兼容对应 1.x.1，不能随意改成 Torch 2.x，也不要同时安装 `mmcv` 与 `mmcv-full`。

```bash
conda create -y --prefix "${INSTALL_ENV_ROOT}/semiuir" python=3.8.20
conda run --prefix "${INSTALL_ENV_ROOT}/semiuir" python -m pip install \
  'torch==1.8.1+cu111' 'torchvision==0.9.1+cu111' \
  --find-links https://download.pytorch.org/whl/torch_stable.html
conda run --prefix "${INSTALL_ENV_ROOT}/semiuir" python -m pip install \
  -r deployment/environments/requirements-semiuir.txt
conda run --prefix "${INSTALL_ENV_ROOT}/semiuir" python -c \
  'import torch,mmcv; from mmcv.ops import get_compiling_cuda_version; print(torch.__version__,mmcv.__version__,get_compiling_cuda_version())'
```

如果对应平台没有预编译 wheel，需要匹配 Torch/CUDA 编译 MMCV；不能把源码编译失败当作已完成部署。具体规则见 [MMCV 1.6.2 官方安装说明](https://mmcv.readthedocs.io/en/v1.6.2/get_started/installation.html)。

## SS-UIE：CUDA 11.8 编译扩展

当前锁定 `torch==2.1.2+cu118`、`torchvision==0.16.2+cu118`、`mamba-ssm==1.1.1`、`causal-conv1d==1.1.1`。先装 Torch 和构建工具，再在有兼容 CUDA Toolkit/`nvcc` 的环境中安装扩展；只装 Torch wheel 不会自动提供完整的 CUDA 编译工具链。

```bash
conda create -y --prefix "${INSTALL_ENV_ROOT}/ssuie" python=3.10.21
conda run --prefix "${INSTALL_ENV_ROOT}/ssuie" python -m pip install \
  'torch==2.1.2+cu118' 'torchvision==0.16.2+cu118' \
  --extra-index-url https://download.pytorch.org/whl/cu118
conda run --prefix "${INSTALL_ENV_ROOT}/ssuie" python -m pip install \
  'packaging==26.3' 'ninja==1.13.2' 'setuptools==69.5.1' 'wheel==0.47.0'
```

在目标设备配置好匹配的 CUDA 11.8 Toolkit（例如由管理员安装，或在这个新环境中安装 NVIDIA 官方提供的 `cuda-nvcc`、开发头文件），确认 `nvcc --version` 和 `CUDA_HOME` 指向正确工具链，再执行：

```bash
conda run --prefix "${INSTALL_ENV_ROOT}/ssuie" python -m pip install \
  --no-build-isolation -r deployment/environments/requirements-ssuie.txt
conda run --prefix "${INSTALL_ENV_ROOT}/ssuie" python -c \
  'import torch,mamba_ssm,causal_conv1d,selective_scan_cuda,causal_conv1d_cuda; print(torch.__version__,torch.version.cuda)'
```

适配 wheel 或本地编译必须匹配 Python、Torch、CUDA、C++ ABI 与目标 GPU；失败时不能改装最新 Mamba 后假定旧网络等价可用。这里使用版本对应的 [Mamba v1.1.1 安装说明](https://github.com/state-spaces/mamba/blob/v1.1.1/README.md)，而不是当前 main 分支的新版本安装方式。

SS-UIE 的 Conda 历史记录含 setuptools 83.0.0，但当前实际 pip distribution 是 69.5.1；本 requirements 锁定实际版本，不尝试修复原环境的 440 条缺失文件记录。已有环境完全未改。

## 验证范围

本次已核对 requirements 与实际包元数据一致、文件不包含本机路径/本地 wheel URL；没有在原环境执行包安装，也没有在另一台新设备完整重建九个环境。首次部署仍需逐方法、逐指标做小样本实际 GPU 验收。环境文件只提供复现依据，不把“包已安装”当作“所有 GPU 模型推理已验证”。
