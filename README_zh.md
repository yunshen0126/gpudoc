# gpudoc

面向个人显卡（4GB–32GB）到多卡服务器（A100/H100/MI300X 等）的显存体检、PyTorch OOM 源码行定位、自动修复与模型启动参数工具。

[![CI](https://github.com/yunshen0126/gpudoc/actions/workflows/ci.yml/badge.svg)](https://github.com/yunshen0126/gpudoc/actions/workflows/ci.yml)
[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

![gpudoc demo](assets/demo.gif)

写这个工具主要是受够了三件事：Windows 上 `nvidia-smi` 的进程列表整排都是 `N/A`，看不出谁占了显存；PyTorch 报 `CUDA out of memory` 只把堆栈停在 `torch.nn` 内部，不告诉你哪一行在漏计算图；每次本地跑 8B/14B/32B 模型或微调还要先下载几十 GB 权重、爆了再重调。

## 能做什么

- **抓出真实进程显存占用**：在 Windows 下读取 PDH 性能计数器（直接显示每个进程的独占显存和共享内存溢出，识别动态壁纸、浏览器和远控推流软件），在 Linux 多卡服务器上标出挂起不释放显存的僵尸计算进程。
- **OOM 源码行号定位 + 9 条 PyTorch AST 自动修复**：不改训练脚本就能通过 `gpudoc run` 在爆显存瞬间抓出持张量最多的 `file.py:line`；用 `gpudoc fix` 扫描单文件或整个源码目录，修复忘记 `.item()`、收集输出张量未 `.detach().cpu()`、评估循环缺 `inference_mode()`、`gradient_checkpointing_enable()` 未关 `use_cache`、循环里滥调 `torch.cuda.empty_cache()`、`DataLoader` 缺 `pin_memory`/`persistent_workers` 等常见坑，并支持 `--verify` 修复前后实机对比。
- **不下载权重先算显存并出启动命令**：内置 Qwen3（4B–32B / 30B-A3B）、Qwen2.5、Gemma-3（4B–27B）、DeepSeek-R1/V3、Llama-3.x、FLUX.1、Wan2.1，也支持读取约 2 KB 的 HuggingFace `config.json`（含多模态 `text_config`），直接算出各精度显存占用与可复制的 Ollama / `llama-server` / vLLM 启动命令。
- **实时监控、Web 面板与防爆护航**：内置全屏终端面板（`gpudoc ui`）、多卡 Web 实时仪表盘（`gpudoc serve`）、单文件离线 HTML 显存时间线显微镜（`gpudoc run --trace`），以及防爆清场和飞书/钉钉/企业微信/Discord 告警（`gpudoc run --shield`）。
- **接入 AI 编程助手**：运行 `gpudoc mcp` 启动原生 stdio MCP 服务，让 Cursor、Claude Code 或 Antigravity 在跑命令前先读取真机显存。

## 安装

```bash
pip install git+https://github.com/yunshen0126/gpudoc.git
```

或者克隆源码本地安装（开发模式）：

```bash
git clone https://github.com/yunshen0126/gpudoc.git
cd gpudoc
pip install -e ".[dev]"
```

基础命令（`scan`、`watch`、`ui`、`serve`、`can`、`launch`、`fix`、`mcp`）无需安装 `torch` 即可运行；只有跑 PyTorch 实测、Batch 寻优和 OOM 堆栈定位时才需要 `torch`。

## 常用命令

终端里直接输入 `gpudoc` 会进入交互式控制台（支持 `/scan`、`谁占了显存` 等自然语言），也可以直接调用子命令：

```bash
gpudoc --oneshot               # 秒级查清谁占了显存，并提示可回收的后台软件
gpudoc scan --all --cmd        # 扫描多卡服务器全部 GPU，排查僵尸进程并选出最空闲显卡
gpudoc watch --duration 0      # 实时监测 GPU 利用率、频率、温度与 CPU 抢占（Ctrl+C 退出）
gpudoc ui                      # 打开全屏终端监控面板
gpudoc serve --port 8765       # 启动多卡 Web 实时仪表盘与 REST API
gpudoc run train.py            # 零侵入运行脚本，爆显存自动抓源码行号
gpudoc run --trace train.py    # 导出单文件离线交互式 HTML 显存时间线
gpudoc fix src/                # 递归审计整个目录的 OOM 隐患（默认仅预览 diff）
gpudoc fix train.py --verify   # 自动打补丁（保留 .bak 备份）并在真机复跑对比
gpudoc can qwen3-8b            # 0 下载估算模型显存与最大安全上下文
gpudoc launch qwen3-8b         # 按当前空闲显存生成 Ollama / llama-server / vLLM 启动命令
gpudoc bench --quick           # 实测 GEMM 算力、显存带宽与 PCIe 传输速度
gpudoc fit --preset resnet50   # 二分查找 FP32 / FP16 / BF16 / 梯度检查点的最大安全 Batch
```

## 真机界面截图与实测数据（RTX 3060 12GB）

### 1. 多卡 Web 实时仪表盘（`gpudoc serve`）
![gpudoc Web 仪表盘](assets/web_cockpit.png)

### 2. OOM 验尸官与显存时间线显微镜（`gpudoc run --trace examples/leaky_oom_demo.py`）
```text
OOM 显存验尸官 — 案发现场精准定位
疑似计算图持续泄漏（同一行代码反复累积张量/未调 .item()）

主要涉案代码位置（按崩溃瞬间活跃显存排序）：
  1. examples/leaky_oom_demo.py:21 in train_with_leak()  (2136.1 MiB, 134 blocks)
          20 |     for step in range(200):
      >   21 |         out = model(x)
          22 |         loss = (out ** 2).mean()
          23 |         # BUG: forgetting .item() retains the entire autograd graph in VRAM every step!
          24 |         loss_history.append(loss)
```
![gpudoc 显存显微镜](assets/trace_microscope.png)

运行 `gpudoc fix examples/leaky_oom_demo.py --verify` 后，会自动把第 24 行修成 `loss_history.append(loss.item())`，实机复跑从 `3414 MiB OOM` 变成 `1398 MiB` 顺利跑通。离线 HTML 示例见 [`assets/trace_demo.html`](assets/trace_demo.html)。

### 3. 预估显存 vs 真机 CUDA 实测对比（RTX 3060 12GB，Windows 11，PyTorch 2.5.1）

| 测试场景 | 真机 CUDA 实际预留显存 | `gpudoc` 输出 | 差值与原因说明 |
| :--- | :---: | :---: | :--- |
| **GPT-2-Small FP16** (`0.124B`, seq `1024`) | `0.29 GB`（纯权重 + KV） | `0.98 GB`（`can` 预估） | 预留了约 `0.69 GB` CUDA 上下文与推理运行时安全余量 |
| **Qwen2.5-1.5B FP16** (`1.54B`, seq `2048`) | `2.95 GB`（纯权重 + KV） | `3.86 GB`（`can` 预估） | 预留了约 `0.91 GB` 运行时与激活缓冲（防卡边爆显存） |
| **Qwen2.5-3B FP16** (`3.09B`, seq `2048`) | `5.85 GB`（纯权重 + KV） | `6.98 GB`（`can` 预估） | 预留了约 `1.13 GB` 运行时与推理峰值安全缓冲 |
| **ResNet50 训练** (`batch=64`, FP32 -> AMP FP16) | `6390 MiB` -> `3322 MiB` | `188.5/s` -> `343.8/s` | `gpudoc fit` 实机寻优对比（提速 `1.82x`，显存降 `48%`） |

![Can I Run Qwen2.5-7B](assets/can_i_run_qwen7b.svg)
![Fit ResNet50](assets/fit_resnet50.svg)

## 硬件兼容性与说明

已在 **Python 3.10 – 3.13** 及 Windows / Linux / macOS 环境下测试：

| 硬件与系统 | 监控与大模型估算 (`scan` / `watch` / `can` / `launch`) | AST 修复 (`fix`) | PyTorch 压测与 OOM 追踪 (`bench` / `fit` / `run`) |
| :--- | :--- | :---: | :--- |
| **NVIDIA 显卡 (GTX 10/16, RTX 20–50, T4/A100/H100)** | NVML + `nvidia-smi` + Win PDH | 支持 | 完整支持（老卡自动跳过不支持的 BF16/TF32） |
| **AMD 显卡 (Linux ROCm)** | `rocm-smi --json` + `HIP_VISIBLE_DEVICES` | 支持 | 兼容 PyTorch ROCm 后端（`torch.version.hip`） |
| **AMD Radeon / Intel Arc (Windows)** | 读取注册表显存 + Win PDH | 支持 | Windows 原生驱动无 CUDA，探针需配合 GPU 后端使用 |
| **Intel Arc / 数据中心 GPU (Linux)** | `xpu-smi discovery --json` | 支持 | 支持监控与显存估算 |
| **Apple Silicon (M1–M4 macOS)** | 统一内存读取（按约 75% 可用上限） | 支持 | 静态修复、显存计算与启动参数全支持；CUDA 探针不适用 |
| **无显卡 / 云端 CI 服务器** | 传 `--vram-gb` 即可计算 | 支持 | 无 `torch` 时自动降级 |

使用边界与注意事项：
- **不改驱动、不刷 BIOS、不加载内核模块**：纯用户态 Python 工具，不会对系统底层稳定性带来风险。
- **默认只读预览**：`scan`、`watch`、`can`、`launch` 以及不带 `--apply` 的 `fix` 都不会改动文件或杀进程；`fix --apply` 修改前会自动生成 `.bak` 备份文件。
- **验证说明**：NVIDIA Windows 11 真机（RTX 3060 12GB）和无卡 CI 均已完成全量测试；AMD ROCm、Intel XPU、Apple Silicon 的读取解析目前通过单元模拟测试验证，欢迎用对应真机跑一遍并通过 [硬件兼容性反馈模板](.github/ISSUE_TEMPLATE/hardware_report.md) 提交测试输出。

## 接入 MCP（Cursor / Claude Code / Antigravity）

执行下面的命令生成配置 JSON，粘贴到对应编辑器的 MCP 设置即可：

```bash
gpudoc mcp --print-config
```

会暴露 7 个工具：`gpudoc_scan`、`gpudoc_watch`、`gpudoc_can_i_run`、`gpudoc_bench`、`gpudoc_fit`、`gpudoc_fix_preview`、`gpudoc_launch_plan`。

## 开源协议

MIT — 详见 [LICENSE](LICENSE)。
