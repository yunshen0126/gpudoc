# gpudoc

<div align="center">

**面向开发者与 AI Coding Agent 的全能显卡 & 显存医生。**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Native](https://img.shields.io/badge/MCP-Native%20Server-purple.svg)](#-给-ai-coding-agent-装上显卡外眼gpudoc-mcp)
[![Bilingual](https://img.shields.io/badge/i18n-English%20%7C%20%E4%B8%AD%E6%96%87-cyan.svg)](README.md)

[English](README.md) | [简体中文](README_zh.md)

</div>

---

别再凭感觉猜 `batch_size`、盯着 Windows `nvidia-smi` 里满屏的 `N/A` 发呆，也别再被一句冰冷的 `CUDA out of memory` 折磨了。

`gpudoc` 是一个轻量、零臃肿的 CLI + Agent 式交互终端 + 原生 MCP Server，专为 **8GB–16GB 小显存炼丹党、本地大模型玩家、Mac Apple Silicon 用户和多人共享 Linux GPU 服务器** 打造。

## 为什么选择 `gpudoc`？

* **破解 Windows `nvidia-smi` 全是 `N/A`**：毫秒级读取 Windows 原生 PDH 计数器，曝光每个软件的独占显存与共享溢出，自动合并重复网页进程。
* **零侵入 `OOM 验尸官` (`gpudoc run train.py`)**：不用改一行代码，崩溃瞬间抓取 PyTorch 显存分配快照，**精准指出泄漏/忘加 `torch.no_grad()` 的文件名、行号和上下文源码**。
* **一键优雅清场 + 训完自动恢复 (`gpudoc boost train.py`)**：训前调用官方接口卸载空闲 Ollama 模型、暂停动态壁纸，任务结束或 `Ctrl+C` 后自动恢复壁纸播放。
* **0 下载显存算命师 (`gpudoc can qwen2.5-7b`)**：只拉 ~2 KB `config.json` 或内置架构表，1 秒算出 FP16 / INT8 / Q4 / LoRA / QLoRA 能不能跑 + Q4 最大安全上下文长度。
* **防 WDDM 隐形溢出的 PyTorch 调优 (`gpudoc fit`)**：自动拆解权重/梯度/优化器/激活/碎片，二分搜出安全 Batch 与 3 秒 TL;DR 结论，并支持导出暗黑极客风 SVG 战报卡片（`--export card.svg`）。
* **多卡 Linux 服务器适配 (`scan --all --cmd` / `watch`)**：支持 `CUDA_VISIBLE_DEVICES` 映射、抓僵尸进程、实时揪出过热降频/DataLoader 饿死/宿主机抢 CPU 的元凶。
* **原生零依赖 MCP Server (`gpudoc mcp`)**：一行接入 Cursor / Claude Code / Antigravity，让 AI 自己查真机显存和瓶颈。

---

## 快速上手

```bash
pip install gpudoc
# 或源码安装：
pip install -e ".[dev]" --no-build-isolation
```

在终端直接输入 `gpudoc` 即可进入 **Agent 风格交互式控制台（`gpudoc › `）**，支持 `/scan`、`/ui`、`/can qwen2.5-7b`、`谁占了显存`、`能跑 deepseek-r1-14b 吗` 等大白话交互；也可以直接跑子命令：

```bash
gpudoc --oneshot               # 瞬间显存体检（无需 torch，<0.8秒）
gpudoc scan --all --cmd        # 多卡服务器扫描 + 僵尸识别 + 最干净显卡推荐
gpudoc ui                      # 全屏交互式监控指挥舱（方向键+快捷键操作）
gpudoc watch --duration 0      # 实时波形监测（0=持续直到 Ctrl+C）
gpudoc doctor                  # 扫描 + 3 秒实时综合体检
gpudoc clean --dry-run         # 预演优雅清理（Ollama + 动态壁纸）
gpudoc boost train.py          # 自动清场 + 挂载验尸官 + 训完自动恢复壁纸
gpudoc run train.py            # 零侵入运行并挂载 OOM 验尸官
gpudoc can qwen2.5-7b          # 0 下载显存与最大上下文算命
gpudoc bench --quick           # 实测 GEMM 算力、显存带宽、PCIe 锁页提速与拐点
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

运行 `gpudoc mcp --print-config`，把输出的 JSON 粘贴进 Cursor、Claude Code 或 Antigravity 的 MCP 配置里，AI 就能直接调用 `gpudoc_scan`、`gpudoc_watch`、`gpudoc_can_i_run`、`gpudoc_bench` 和 `gpudoc_fit` 实现真机闭环调优。

## 开源协议

MIT
