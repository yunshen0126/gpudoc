# gpudoc

<div align="center">

**面向开发者与 AI Coding Agent 的全能显卡 & 显存医生。**

[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Native](https://img.shields.io/badge/MCP-Native%20Server-purple.svg)](#-给-ai-coding-agent-装上显卡外眼gpudoc-mcp)
[![Bilingual](https://img.shields.io/badge/i18n-English%20%7C%20%E4%B8%AD%E6%96%87-cyan.svg)](README.md)

[English](README.md) | [简体中文](README_zh.md)

<br /><br />

![gpudoc Demo](assets/demo.gif)

</div>

---

不用凭感觉猜 `batch_size`，也不用对着 Windows `nvidia-smi` 里满屏的 `N/A` 和一句 `CUDA out of memory` 发愁。

`gpudoc` 把 CLI、自然语言交互终端、Web 仪表盘和 MCP 服务合成一个轻工具，适合 **8GB–16GB 本地显卡训练/微调、本地大模型推理、Apple Silicon Mac 以及多人共享的 Linux GPU 服务器**。

## 核心能力

* **读出 Windows 隐藏的显存占用**：直接读取 Windows PDH 性能计数器，按软件合并每个进程的独占显存与共享内存溢出，识别动态壁纸、浏览器和远控推流软件（如 UU 远程、ToDesk、向日葵）占用的显存。
* **OOM 定位与 AST 自动修复 (`gpudoc run` / `gpudoc fix`)**：不改业务代码即可在显存溢出瞬间定位具体的 `file.py:line`；`gpudoc fix src/` 支持扫描整个项目目录，`gpudoc fix train.py --verify` 能在补丁后实机对比“修复前 OOM vs 修复后跑通”。
* **离线显存时间线显微镜 (`gpudoc run --trace`)**：生成零外链单文件 HTML（示例见 [`assets/trace_demo.html`](assets/trace_demo.html)），展示高分屏双轴曲线、OOM 位置标记与 Top-15 分配热点源码，并附带一键复制修复命令。
* **训练防爆护航 (`gpudoc run --shield`)**：自动配置 `expandable_segments:True`，空闲显存跌破阈值或出现 WDDM 共享溢出时盘中清场，保留崩溃现场 JSON，并支持飞书、钉钉、企业微信、Discord、Slack 推送通知。
* **模型显存估算与启动参数 (`gpudoc can` / `gpudoc launch`)**：只拉 ~2 KB `config.json` 或内置架构表即可算出 FP16 / INT8 / Q4 / LoRA / QLoRA 显存预算，自动给出 Ollama、`llama-server`（含分层卸载 `-ngl`）与 vLLM 的可复制命令。
* **多卡 Web 实时仪表盘 (`gpudoc serve`)**：浏览器打开即可看多卡历史曲线、搜索过滤进程、安全清场，还内置交互式大模型显存估算与启动命令生成器（支持 `--token` 鉴权与中英切换）。
* **训前清场与训后恢复 (`gpudoc run --boost`)**：运行前卸载空闲 Ollama 模型、暂停动态壁纸，任务结束或 `Ctrl+C` 退出后自动恢复壁纸。
* **原生 MCP Server (`gpudoc mcp`)**：一行配置接入 Cursor、Claude Code 或 Antigravity，让编码助手直接读取真机显存、诊断瓶颈与预览修复方案。

---

## 支持的显卡、系统与 Python 版本

兼容 **Python 3.10 – 3.13** 以及 **Windows / Linux / macOS**：

| 硬件与平台 | 显存雷达 / 实时监控 / Web / 模型估算 (`scan` / `watch` / `ui` / `serve` / `can` / `launch`) | AST 源码审计修复 (`fix`) | PyTorch 压测 / 寻优 / OOM 验尸 (`bench` / `fit` / `run`) |
| :--- | :---: | :---: | :---: |
| **NVIDIA 显卡 (GTX 10/16, RTX 20/30/40/50, T4/A100/H100)** | ✅ NVML + `nvidia-smi` + Win PDH | ✅ | ✅ 完整支持（老卡自动跳过不支持的 BF16/TF32） |
| **AMD 显卡 (Linux ROCm)** | ✅ `rocm-smi` + `HIP_VISIBLE_DEVICES` | ✅ | ✅ 兼容 PyTorch ROCm 后端 |
| **AMD Radeon / Intel Arc (Windows)** | ✅ 读取注册表物理显存 + PDH 分进程占用 | ✅ | 仅靠 Windows 原生显示驱动无法跑 CUDA 探针（需 PyTorch GPU 后端） |
| **Intel Arc / 数据中心 GPU (Linux)** | ✅ `xpu-smi discovery --json` | ✅ | 仅监控与模型估算，CUDA 探针需 GPU 后端 |
| **Apple Silicon (M1 / M2 / M3 / M4 macOS)** | ✅ 读取统一内存估算（约 75% 可用上限） | ✅ | 静态修复、显存计算与启动推荐全支持；CUDA 探针不适用 |
| **无显卡 / 云端 CI 服务器** | ✅ 传 `--vram-gb` 即可算显存与出启动命令 | ✅ | 无需安装 `torch` 即可运行核心工具 |

---

## 快速上手

```bash
pip install gpudoc
# 或源码安装：
pip install -e ".[dev]" --no-build-isolation
```

在终端直接输入 `gpudoc` 即可进入 **Agent 风格交互式控制台（`gpudoc › `）**，支持 `/scan`、`/ui`、`/can qwen2.5-7b`、`谁占了显存`、`能跑 deepseek-r1-14b 吗` 等大白话交互；也可以直接跑子命令：

```bash
gpudoc --oneshot               # 快速显存体检（无需 torch）
gpudoc scan --all --cmd        # 多卡服务器扫描 + 僵尸进程排查 + 推荐空闲卡
gpudoc ui                      # 终端全屏交互式监控面板
gpudoc serve --port 8765       # 多卡 Web 实时仪表盘 + 模型计算器 + REST API
gpudoc watch --duration 0      # 实时波形监测（0=持续直到 Ctrl+C）
gpudoc doctor                  # 显存扫描 + 3 秒实时综合检查
gpudoc clean --dry-run         # 预演后台清理（Ollama + 动态壁纸）
gpudoc run --boost train.py    # 训前清场 + OOM 定位 + 训后自动恢复壁纸
gpudoc run --trace train.py    # 运行并生成离线交互式显存显微镜 HTML
gpudoc run --shield train.py   # 盘中低显存救援、温控与 Webhook 告警
gpudoc fix train.py --verify   # 单文件 AST 自动修复并实机验证（也支持 `gpudoc fix src/` 扫全项目）
gpudoc can qwen2.5-7b          # 0 下载估算各精度显存与安全上下文
gpudoc launch qwen2.5-7b       # 生成 Ollama / llama-server / vLLM 启动命令（加 --exec 直接启动）
gpudoc bench --quick           # 实测 GEMM 算力、显存带宽、PCIe 速率与 Roofline 拐点
gpudoc fit --preset resnet50   # PyTorch 显存解剖与安全 Batch 自动寻优
gpudoc mcp --print-config      # 输出 Cursor / Claude Code / Antigravity MCP 配置
```

---

## RTX 3060 12GB 真机实测展示

### 1. OOM 验尸官抓出漏显存源码行（`gpudoc run examples/leaky_oom_demo.py`）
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

### 2. 0 下载模型算命卡片（`gpudoc can qwen2.5-7b --export assets/can_i_run_qwen7b.svg`）
![Can I Run Qwen2.5-7B](assets/can_i_run_qwen7b.svg)

### 3. PyTorch 提速战报卡片（`gpudoc fit --preset resnet50 --max-batch 128 --export assets/fit_resnet50.svg`）
![Fit ResNet50](assets/fit_resnet50.svg)

---

## 给 AI Coding Agent 装上显卡外眼（`gpudoc mcp`）

运行 `gpudoc mcp --print-config`，把输出的 JSON 粘贴进 Cursor、Claude Code 或 Antigravity 的 MCP 配置里，AI 就能直接调用 `gpudoc_scan`、`gpudoc_watch`、`gpudoc_can_i_run`、`gpudoc_bench`、`gpudoc_fit`、`gpudoc_fix_preview` 和 `gpudoc_launch_plan` 实现真机闭环调优。

## 开源协议

MIT
