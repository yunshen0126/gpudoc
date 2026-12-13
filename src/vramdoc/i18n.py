"""Bilingual i18n support (Chinese / English) with automatic OS detection."""

from __future__ import annotations

import locale
import os
import sys
from typing import Optional


def detect_lang(explicit: Optional[str] = None) -> str:
    """Resolve UI language ('zh' or 'en') from flag, env var, or OS locale."""
    if explicit and explicit.lower() in ("zh", "en"):
        return explicit.lower()

    env_lang = os.environ.get("VRAMDOC_LANG", "").strip().lower()
    if env_lang in ("zh", "en"):
        return env_lang
    if env_lang.startswith("zh"):
        return "zh"

    if sys.platform == "win32":
        try:
            import ctypes

            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            # Primary language ID 0x04 == LANG_CHINESE
            if (lang_id & 0x3FF) == 0x04:
                return "zh"
        except Exception:
            pass

    try:
        loc, _ = locale.getlocale()
        if loc and (loc.lower().startswith("zh") or "chinese" in loc.lower()):
            return "zh"
    except Exception:
        pass

    return "en"


PROCESS_HINTS: dict[str, dict[str, str]] = {
    "dwm.exe": {
        "zh": "Windows 桌面窗口渲染核心进程（系统必需）",
        "en": "Windows Desktop Window Manager (system essential)",
    },
    "csrss.exe": {
        "zh": "Windows 系统关键图形子系统（系统必需）",
        "en": "Windows Client/Server Runtime (system essential)",
    },
    "explorer.exe": {
        "zh": "Windows 资源管理器桌面（系统必需）",
        "en": "Windows Explorer shell (system essential)",
    },
    "wallpaper64.exe": {
        "zh": "动态壁纸（训练前建议暂停/退出，可同时降低 dwm 占用与空载 GPU 消耗）",
        "en": "Wallpaper Engine (pause before training; also cuts dwm VRAM & idle load)",
    },
    "wallpaper32.exe": {
        "zh": "动态壁纸（训练前建议暂停/退出，可同时降低 dwm 占用与空载 GPU 消耗）",
        "en": "Wallpaper Engine (pause before training; also cuts dwm VRAM & idle load)",
    },
    "nvidia overlay.exe": {
        "zh": "NVIDIA 屏幕浮层录制（可关闭以省显存）",
        "en": "NVIDIA In-Game Overlay (disable to free VRAM)",
    },
    "obs64.exe": {
        "zh": "OBS 录屏/推流（不用时关闭）",
        "en": "OBS Studio (close when not recording)",
    },
    "obs32.exe": {
        "zh": "OBS 录屏/推流（不用时关闭）",
        "en": "OBS Studio (close when not recording)",
    },
    "ollama.exe": {
        "zh": "本地 Ollama 大模型服务（可用 ollama stop 卸载）",
        "en": "Ollama LLM service (run `ollama stop <model>` to unload)",
    },
    "ollama_llama_server.exe": {
        "zh": "Ollama 模型推理后台（不用时建议停止）",
        "en": "Ollama runner process (stop when idle)",
    },
    "lm studio.exe": {
        "zh": "LM Studio 本地大模型（训练前先卸载模型）",
        "en": "LM Studio (unload model before training)",
    },
    "steam.exe": {
        "zh": "Steam 客户端（不玩游戏时可退出）",
        "en": "Steam client (close if not gaming)",
    },
    "steamwebhelper.exe": {
        "zh": "Steam 网页组件（退出 Steam 可一并释放）",
        "en": "Steam web helper (quit Steam to reclaim)",
    },
    "msedge.exe": {
        "zh": "Edge 浏览器硬件加速（可关掉不用的标签页）",
        "en": "Edge GPU acceleration (close idle tabs)",
    },
    "chrome.exe": {
        "zh": "Chrome 浏览器硬件加速（可关掉不用的标签页）",
        "en": "Chrome GPU acceleration (close idle tabs)",
    },
    "firefox.exe": {
        "zh": "Firefox 浏览器硬件加速（可关掉不用的标签页）",
        "en": "Firefox GPU acceleration (close idle tabs)",
    },
    "msedgewebview2.exe": {
        "zh": "软件内置 WebView2 网页组件（随宿主软件开启）",
        "en": "Embedded WebView2 GPU renderer",
    },
    "winword.exe": {
        "zh": "Word 图形加速（不用时关闭可省显存）",
        "en": "Microsoft Word hardware acceleration",
    },
    "excel.exe": {
        "zh": "Excel 图形加速（不用时关闭可省显存）",
        "en": "Microsoft Excel hardware acceleration",
    },
    "powerpnt.exe": {
        "zh": "PowerPoint 图形加速（不用时关闭可省显存）",
        "en": "Microsoft PowerPoint hardware acceleration",
    },
    "weixin.exe": {
        "zh": "微信桌面端界面硬件加速",
        "en": "WeChat desktop GPU acceleration",
    },
    "wechatappex.exe": {
        "zh": "微信小程序/内置网页硬件加速",
        "en": "WeChat mini-program GPU renderer",
    },
    "qq.exe": {
        "zh": "QQ 桌面端界面硬件加速",
        "en": "QQ desktop GPU acceleration",
    },
    "code.exe": {
        "zh": "VS Code 界面硬件渲染",
        "en": "VS Code Electron GPU compositor",
    },
    "antigravity.exe": {
        "zh": "Antigravity IDE 界面硬件渲染",
        "en": "Antigravity IDE GPU compositor",
    },
    "flclash.exe": {
        "zh": "代理客户端界面渲染",
        "en": "Proxy GUI client GPU rendering",
    },
    "cefrendererprocess.exe": {
        "zh": "桌面软件内置 CEF 浏览器进程",
        "en": "Embedded CEF renderer process",
    },
    "imeservice.exe": {
        "zh": "输入法界面渲染服务",
        "en": "Input method GPU rendering service",
    },
    "windowsterminal.exe": {
        "zh": "Windows 终端渲染",
        "en": "Windows Terminal GPU renderer",
    },
}


STRINGS: dict[str, dict[str, str]] = {
    "zh": {
        # Tags
        "tag_reclaimable_high": "显存刺客",
        "tag_reclaimable_app": "常用软件",
        "tag_ai_compute": "AI 计算",
        "tag_system_essential": "系统必需",
        "tag_other": "其他进程",
        "tag_zombie": "疑似僵尸",
        # Generic hints
        "hint_system": "Windows 核心桌面/系统进程（保持运行）",
        "hint_ai": "Python / AI 计算进程",
        "hint_other": "后台 GPU 加速进程",
        "hint_zombie": "疑似卡死/闲置的计算进程，占用了 {mb:.0f} MB 显存",
        # Scan
        "scan_title": "vramdoc 显存体检",
        "scan_verdict_clean": "当前可用显存 {free_gb:.1f} GB（{free_mb:.0f} MiB），显存环境干净，可直接训练或推理。",
        "scan_verdict_reclaim": "当前可用显存 {free_gb:.1f} GB（{free_mb:.0f} MiB）；训练前清理后台软件可再腾出约 {reclaim:.0f} MiB。",
        "scan_gpu_line": "GPU {idx}: {name} ({model}, 驱动 {drv})",
        "scan_vram_bar": "已用显存 {used:.0f} / {total:.0f} MiB ({pct:.1f}%)   空闲 {free:.0f} MiB",
        "scan_hw_line": "利用率: {util}   温度: {temp}   功耗: {pwr}",
        "scan_table_title": "显存占用排行（按进程合并，Top {top}）",
        "scan_table_title_raw": "显存占用明细（按 PID，Top {top}）",
        "col_pid": "PID",
        "col_pids": "PID / 实例数",
        "col_user": "用户",
        "col_process": "进程名",
        "col_dedicated": "独占显存",
        "col_shared": "共享溢出",
        "col_tag": "分类",
        "col_note": "大白话说明",
        "scan_empty": "暂无超过 1 MiB 的 GPU 显存占用进程",
        "scan_action_title": "训前清场建议",
        "scan_reclaim_summary": "可回收显存：约 {reclaim:.0f} MiB（高优先级：{high:.0f} MiB） | 共享显存总量：{shared:.0f} MiB",
        "tip_zombie": "检测到疑似卡死/闲置的计算进程占用显存：{items}，确认无用后可结束以释放。",
        "tip_assassin": "发现高优先级“显存刺客”（{names}，直接占用 {mb:.0f} MiB）；暂停动态壁纸或录屏浮层还能顺带降低 dwm.exe 占用。",
        "tip_app": "关闭或最小化不用的桌面软件（{names}）可再腾出约 {mb:.0f} MiB 显存。",
        "tip_spill": "当前 Python 计算进程已溢出 {mb:.0f} MiB 到 Windows 共享内存，训练速度会大幅下降，建议调小 batch size 或开启 AMP。",
        "tip_idle_util": "当前无训练任务，但空载 GPU 利用率达 {util:.0f}%（通常由动态壁纸或浏览器视频引起）。",
        "tip_clean": "当前后台显存很干净，可以直接启动训练。",
        "scan_all_title": "vramdoc 多卡总览",
        "col_gpu": "卡号",
        "col_name": "显卡型号",
        "col_free": "空闲显存",
        "col_used_total": "已用 / 总计",
        "col_util": "利用率",
        "col_temp": "温度",
        "col_procs": "进程数",
        "recommended_gpu": "最推荐使用的干净显卡：CUDA:{idx}（{name}，空闲 {free:.0f} MiB）",
        # Watch
        "watch_live_title": "vramdoc watch — 实时状态监控中",
        "watch_live_hint_timed": "已采集 {elapsed:.1f}s / {total:.1f}s（按 Ctrl+C 可提前结束并生成诊断）",
        "watch_live_hint_cont": "持续监控中，已运行 {elapsed:.1f}s（按 Ctrl+C 结束并生成诊断报告）",
        "watch_live_gpu": "GPU 利用率",
        "watch_live_mem": "显存占用  ",
        "watch_live_trend": "近期波动  ",
        "watch_live_meta": "温度 {temp}  |  频率 {clk}  |  宿主机 CPU {cpu:.1f}%  |  样本 {n}",
        "watch_title": "vramdoc watch — 实时运行诊断报告",
        "watch_header_scope_all": "全部进程",
        "watch_header_scope_pid": "目标 PID {pid}",
        "watch_summary_1": "GPU {idx}: {name} | 监控窗口 {dur:.1f}s（{n} 次采样） | 范围：{scope}",
        "watch_summary_2": "GPU 平均利用率 {avg:.1f}%（最低 {min:.0f}% / 最高 {max:.0f}%，空闲占比 {idle:.0f}%） | 显存控制器负载 {mem:.1f}%",
        "watch_summary_3": "显存变化 {start:.0f} -> {end:.0f} MiB（{delta:+.1f} MiB） | SM 频率 {clk} | 温度 {temp} | 宿主机 CPU {cpu:.1f}%",
        "watch_throttle_title": "NVML 硬件降频 / 功耗限制事件",
        "col_reason": "触发原因",
        "col_samples": "触发采样数",
        "watch_contender_title": "宿主机高 CPU 抢占进程（可能拖慢 DataLoader）",
        "col_cpu_pct": "CPU 占比",
        "watch_findings_title": "核心诊断结论",
        "watch_fix_label": "怎么解决：",
        # Watch finding codes
        "wf_THERMAL_THROTTLE_title": "检测到显卡过热降频",
        "wf_THERMAL_THROTTLE_detail": "最高温度达到 {max_temp}C（采样中触发 {hits}/{n} 次硬件/软件温控降频）。",
        "wf_THERMAL_THROTTLE_fix": "检查机箱/服务器散热风扇或清灰，也可适当限制功耗墙稳住频率。",
        "wf_POWER_CAP_title": "显卡已跑满 TDP 功耗墙",
        "wf_POWER_CAP_detail": "在 {hits}/{n} 次采样中触发 SW_POWER_CAP，同时平均 GPU 利用率达 {avg_gpu}%。",
        "wf_POWER_CAP_fix": "满载算力跑满属正常现象；改用 BF16/FP16 混合精度可提升每瓦吞吐。",
        "wf_WDDM_SHARED_SPILL_title": "目标进程已溢出 {max_shared:.0f} MiB 到 Windows 共享内存",
        "wf_WDDM_SHARED_SPILL_detail": "显存爆了之后系统通过 PCIe 借用内存，训练步速通常会暴跌 5~10 倍。",
        "wf_WDDM_SHARED_SPILL_fix": "减小 batch size，或运行 `vramdoc fit` 测出物理显存安全上限。",
        "wf_VRAM_LEAK_TREND_title": "显存持续单调上涨（+{delta:.1f} MiB / {dur:.1f}s），疑似显存泄漏",
        "wf_VRAM_LEAK_TREND_detail": "采样期间显存几乎每步都在涨，通常是计算图未释放或缓存不断累积。",
        "wf_VRAM_LEAK_TREND_fix": "检查记录 loss 时是否写了 `loss.item()`、验证阶段是否加了 `with torch.no_grad():`，避免把带梯度的张量放进列表。",
        "wf_GPU_STARVATION_title": "显卡“饿死”/ 利用率剧烈锯齿（平均 {avg_gpu}%，{idle_pct:.0f}% 时间闲着）",
        "wf_GPU_STARVATION_detail": "显卡经常干等 CPU 喂数据、频繁做主机同步，或者 batch 太小启动开销大。",
        "wf_GPU_STARVATION_fix": "增大 DataLoader 的 `num_workers`，开启 `pin_memory=True` 和 `persistent_workers=True`，不要每一步都调 `.item()` 或 `.cpu()`。",
        "wf_HOST_CPU_CONTENTION_title": "宿主机 CPU 过载（{avg_cpu}%），隔壁进程在抢资源",
        "wf_HOST_CPU_CONTENTION_detail": "非目标进程正在大量占用 CPU：{names}。",
        "wf_HOST_CPU_CONTENTION_fix": "错峰运行或清理宿主机高 CPU 进程，必要时调整 `num_workers` / `OMP_NUM_THREADS`。",
        "wf_DESKTOP_GRAPHICS_ONLY_title": "当前没有 Python/AI 训练进程（仅桌面与软件图形负载，平均 {avg_gpu}%）",
        "wf_DESKTOP_GRAPHICS_ONLY_detail": "检测到的 GPU 波动（峰值 {max_gpu:.0f}%）来自桌面动态壁纸或浏览器硬件加速，并非训练卡顿。",
        "wf_DESKTOP_GRAPHICS_ONLY_fix": "运行 `vramdoc scan` 即可看清是谁在后台用显卡，跑训练前可先关掉动态壁纸。",
        "wf_IDLE_GPU_NO_COMPUTE_title": "监控窗口内显卡基本处于空闲状态",
        "wf_IDLE_GPU_NO_COMPUTE_detail": "最高 GPU 利用率仅 {max_gpu:.0f}%（当前已用显存 {vram_end:.0f} MiB）。",
        "wf_IDLE_GPU_NO_COMPUTE_fix": "请在跑训练或推理的同时运行 `vramdoc watch --pid <PID>` 来抓运行时瓶颈。",
        "wf_IDLE_GPU_COMPUTE_title": "检测到计算进程占用显存，但 GPU 几乎一直在空转",
        "wf_IDLE_GPU_COMPUTE_detail": "最高利用率仅 {max_gpu:.0f}%（已用显存 {vram_end:.0f} MiB）。",
        "wf_IDLE_GPU_COMPUTE_fix": "程序可能卡在 CPU 数据预处理、磁盘读取、网络下载或分布式 DDP 通信死锁。",
        "wf_HEALTHY_title": "GPU 运行管道非常健康（平均利用率 {avg_gpu}%）",
        "wf_HEALTHY_detail": "未检测到过热降频、显存泄漏趋势或明显的数据饥饿。",
        "wf_HEALTHY_fix": "可保持当前运行；如需进一步压榨吞吐，可跑 `vramdoc fit` 检查混合精度加速空间。",
        # Bench
        "bench_title": "vramdoc bench — 实测硬件算力与带宽天花板",
        "bench_spinner": "正在实测显卡 GEMM 算力、显存带宽与 PCIe 传输速率...",
        "bench_mode_quick": "快速模式",
        "bench_mode_std": "标准模式",
        "bench_summary": "{name}（SM {cc}，{mode}）\n显存拷贝带宽：{bw:.1f} GB/s  |  PCIe 普通内存 H2D：{page:.2f} GB/s  |  PCIe 锁页内存 H2D：{pin:.2f} GB/s",
        "bench_table_title": "各精度实测算力与 Roofline 拐点",
        "col_precision": "精度",
        "col_tflops": "实测矩阵算力",
        "col_ridge": "Roofline 拐点",
        "col_interp": "大白话解释",
        "bench_interp_low": "算术强度要求较低，常规卷积/线性层很容易吃满显卡算力",
        "bench_interp_high": "算力极高，需要足够大的 batch 或矩阵尺寸才能喂饱 Tensor Core",
        # Fit / Diagnosis
        "fit_spinner": "正在进行 PyTorch 显存体检：{msg}",
        "fit_tldr_title": "一句话核心结论（TL;DR）",
        "fit_tldr_body": "推荐直接用 [bold green]{recipe}[/]：最大安全 batch={bs}，吞吐 [bold green]{tps:.1f} 样本/秒[/]{speed_note}，峰值显存 {res:.0f} MiB（安全上限 {budget:.0f} MiB 内）。{accum_note}",
        "fit_tldr_oom": "该模型在当前可用显存（安全预算 {budget:.0f} MiB）下即使 batch=1 也无法装入，建议开启梯度检查点、减小序列/分辨率或先清理后台显存。",
        "fit_speed_vs_fp32": "（比 FP32 快 {x:.2f} 倍）",
        "fit_accum_note": "\n如需等效 batch={target}，建议设置梯度累积 accum_steps={steps}。",
        "fit_header_title": "vramdoc fit — 模型显存体检报告",
        "fit_header_line": "模型：{model}（{params:.2f}M 参数）  |  显卡：{gpu}（总显存 {total:.0f} MiB）\n当前空闲：{free:.0f} MiB  |  安全物理预算（留 {headroom:.0f} MiB 余量）：{budget:.0f} MiB  |  后台可回收：约 {reclaim:.0f} MiB",
        "fit_anat_title": "显存账单拆解（batch={bs}，配置={recipe}）",
        "col_component": "占用项",
        "col_size": "大小",
        "col_share": "占保留显存比例",
        "anat_params": "模型权重与缓冲区",
        "anat_grads": "反向传播梯度",
        "anat_opt": "优化器状态（如 AdamW m/v）",
        "anat_act": "前向激活值（吃显存主力）",
        "anat_frag": "CUDA 缓存与碎片间隙",
        "anat_total": "峰值保留显存合计",
        "anat_alloc_note": "实际分配 {alloc:.1f} MiB",
        "fit_hotspot_title": "最吃显存的 Top-{k} 网络层（单次前向）",
        "col_layer": "层名称",
        "col_type": "层类型",
        "col_shape": "输出张量形状",
        "col_out_size": "输出大小",
        "fit_matrix_title": "不同精度/策略安全 Batch 与速度实测对比",
        "col_recipe": "训练配置",
        "col_max_bs": "最大安全 Batch",
        "col_peak_res": "峰值显存",
        "col_step_ms": "单步耗时",
        "col_tps": "吞吐速度",
        "col_recipe_note": "限制边界",
        "note_capped": "已达设定上限",
        "note_bound_budget": "受安全显存预算限制",
        "note_bound_oom": "触发 CUDA OOM",
        "note_bound_spill": "防止 WDDM 内存溢出截断",
        "note_oom_b1": "即使 batch=1 也超出安全显存",
        "fit_rx_title": "精简优化处方（按收益排序）",
        "rx_impact": "预期收益：",
        "rx_why": "原因说明：",
        "rx_RECLAIM_title": "训前清理后台软件，可腾出约 {mb:.0f} MiB 显存",
        "rx_RECLAIM_impact": "直接增加 +{mb:.0f} MiB 物理显存空间",
        "rx_RECLAIM_detail": "检测到后台 GPU 占用程序（{targets}），训前关闭或暂停可防止显存提前溢出到内存。",
        "rx_AMP_title": "从 FP32 切换到 {label}",
        "rx_AMP_impact": "最大安全 batch {b0} -> {b1}，训练速度提升 {x:.2f} 倍（{t0:.1f} -> {t1:.1f} 样本/秒）",
        "rx_AMP_detail": "开启半精度 + Tensor Core 不仅大幅省显存，还能成倍提速。",
        "rx_FIT_NON_FP32_title": "必须使用 {label} 才能塞进当前物理显存",
        "rx_FIT_NON_FP32_impact": "FP32 下 batch=1 即爆显存；{label} 可安全跑 batch={b1}",
        "rx_FIT_NON_FP32_detail": "FP32 超出当前可用物理显存预算，需要混合精度或梯度检查点。",
        "rx_ACCUM_title": "用梯度累积（accum_steps={steps}）凑出等效 batch={target}",
        "rx_ACCUM_impact": "实际每次只跑 micro-batch={micro} × {steps} 步，不爆显存",
        "rx_ACCUM_detail": "保持与大 batch 一致的收敛效果，同时把峰值显存稳稳锁在物理卡内。",
        "rx_CKPT_title": "激活值占了已分配显存的 {pct:.0f}%，显存吃紧时建议开启梯度检查点",
        "rx_CKPT_impact": "多花约 20% 计算时间，换取 40%~60% 激活显存节省{extra}",
        "rx_CKPT_detail": "前向激活张量是主要显存瓶颈，反向时重算部分模块可大幅抬高 batch 上限。",
        "rx_CKPT_extra": "（实测已把最大安全 batch 扩到 {bs}）",
        "rx_FRAG_title": "CUDA 显存分配器碎片间隙较大（{mb:.0f} MiB）",
        "rx_FRAG_impact": "降低因找不到连续显存块而意外 OOM 的概率",
        "rx_FRAG_detail": "建议开启可扩展显存段，并使用 `optimizer.zero_grad(set_to_none=True)`。",
        "rx_PINNED_title": "在 DataLoader 中开启锁页内存（pin_memory=True）",
        "rx_PINNED_impact": "实测本机 PCIe 传输从 {page:.1f} 提升到 {pin:.1f} GB/s",
        "rx_PINNED_detail": "锁页内存能明显减少数据从内存搬进显存的等待时间。",
        "doctor_title": "vramdoc doctor — 一键综合显存与运行体检",
        "doctor_step_scan": "第 1/2 步：扫描当前显存占用...",
        "doctor_step_watch": "第 2/2 步：实时监测显卡负载与瓶颈（3 秒）...",
    },
    "en": {
        "tag_reclaimable_high": "ASSASSIN",
        "tag_reclaimable_app": "APP",
        "tag_ai_compute": "AI",
        "tag_system_essential": "SYSTEM",
        "tag_other": "OTHER",
        "tag_zombie": "ZOMBIE?",
        "hint_system": "Core OS desktop/shell process (keep running)",
        "hint_ai": "Python / AI compute process",
        "hint_other": "Background GPU-accelerated process",
        "hint_zombie": "Suspected idle/zombie compute holding {mb:.0f} MB VRAM",
        "scan_title": "vramdoc scan — GPU Status",
        "scan_verdict_clean": "Free VRAM: {free_gb:.1f} GB ({free_mb:.0f} MiB). Background is clean for training.",
        "scan_verdict_reclaim": "Free VRAM: {free_gb:.1f} GB ({free_mb:.0f} MiB). Closing idle background apps reclaims ~{reclaim:.0f} MiB.",
        "scan_gpu_line": "GPU {idx}: {name} ({model}, driver {drv})",
        "scan_vram_bar": "Used {used:.0f} / {total:.0f} MiB ({pct:.1f}%)   Free {free:.0f} MiB",
        "scan_hw_line": "Util: {util}   Temp: {temp}   Power: {pwr}",
        "scan_table_title": "VRAM Usage by App (Grouped, Top {top})",
        "scan_table_title_raw": "VRAM Usage by PID (Raw, Top {top})",
        "col_pid": "PID",
        "col_pids": "PID / Count",
        "col_user": "User",
        "col_process": "Process",
        "col_dedicated": "Dedicated",
        "col_shared": "Shared",
        "col_tag": "Tag",
        "col_note": "Action / Note",
        "scan_empty": "No active GPU memory consumers (> 1 MiB)",
        "scan_action_title": "Pre-Train Action Plan",
        "scan_reclaim_summary": "Reclaimable now: ~{reclaim:.0f} MiB (High-priority: {high:.0f} MiB) | Total Shared Mem: {shared:.0f} MiB",
        "tip_zombie": "Suspected idle/zombie compute holding VRAM: {items}. Verify before killing.",
        "tip_assassin": "High-priority VRAM assassins ({names}, {mb:.0f} MB direct); pausing Wallpaper Engine/overlays also drops dwm.exe overhead.",
        "tip_app": "Close/minimize GPU-accelerated desktop apps ({names}) to reclaim ~{mb:.0f} MB.",
        "tip_spill": "Active Python process spilled {mb:.0f} MB into WDDM Shared GPU Memory (slow RAM), degrading speed; lower batch or enable AMP.",
        "tip_idle_util": "Idle GPU utilization is {util:.0f}% without an active compute job (likely animated wallpaper or browser video).",
        "tip_clean": "Background VRAM looks clean for training.",
        "scan_all_title": "vramdoc scan --all — Multi-GPU Overview",
        "col_gpu": "GPU",
        "col_name": "Name",
        "col_free": "Free VRAM",
        "col_used_total": "Used / Total",
        "col_util": "Util",
        "col_temp": "Temp",
        "col_procs": "Procs",
        "recommended_gpu": "Recommended cleanest GPU: CUDA:{idx} ({name}, {free:.0f} MiB free)",
        "watch_live_title": "vramdoc watch — Live Telemetry",
        "watch_live_hint_timed": "Elapsed {elapsed:.1f}s / {total:.1f}s (Ctrl+C to finish early and inspect report)",
        "watch_live_hint_cont": "Continuous mode: {elapsed:.1f}s elapsed (Ctrl+C to stop and summarize)",
        "watch_live_gpu": "GPU Util ",
        "watch_live_mem": "VRAM Used",
        "watch_live_trend": "Util Trend",
        "watch_live_meta": "Temp {temp}  |  Clock {clk}  |  Host CPU {cpu:.1f}%  |  Samples {n}",
        "watch_title": "vramdoc watch — Live Bottleneck & Leak Report",
        "watch_header_scope_all": "All processes",
        "watch_header_scope_pid": "PID {pid}",
        "watch_summary_1": "GPU {idx}: {name} | Window {dur:.1f}s ({n} samples) | Scope: {scope}",
        "watch_summary_2": "GPU Util: {avg:.1f}% avg (min {min:.0f}%, max {max:.0f}%, idle {idle:.0f}%) | Mem Ctrl Util: {mem:.1f}%",
        "watch_summary_3": "VRAM: {start:.0f} -> {end:.0f} MiB ({delta:+.1f} MiB) | SM Clock: {clk} | Temp: {temp} | Host CPU: {cpu:.1f}%",
        "watch_throttle_title": "NVML Hardware/Power Throttle Events",
        "col_reason": "Reason",
        "col_samples": "Samples Triggered",
        "watch_contender_title": "Top Host CPU Contenders (Noisy Neighbors)",
        "col_cpu_pct": "CPU % (Host)",
        "watch_findings_title": "Diagnosis Findings",
        "watch_fix_label": "Fix: ",
        "wf_THERMAL_THROTTLE_title": "GPU thermal throttling detected",
        "wf_THERMAL_THROTTLE_detail": "Max temperature reached {max_temp}C ({hits}/{n} samples throttled).",
        "wf_THERMAL_THROTTLE_fix": "Check airflow/fans, clean dust, or cap power limit slightly for stable clocks.",
        "wf_POWER_CAP_title": "GPU running at TDP power limit",
        "wf_POWER_CAP_detail": "SW_POWER_CAP active in {hits}/{n} samples while GPU util averaged {avg_gpu}%.",
        "wf_POWER_CAP_fix": "Normal under heavy Tensor Core compute; BF16/FP16 yields higher throughput per watt.",
        "wf_WDDM_SHARED_SPILL_title": "Target PID spilled {max_shared:.0f} MB into Windows Shared GPU Memory",
        "wf_WDDM_SHARED_SPILL_detail": "Overflowing dedicated VRAM into system RAM over PCIe slows steps by 5x-10x.",
        "wf_WDDM_SHARED_SPILL_fix": "Lower batch size or run `vramdoc fit` to stay inside physical VRAM.",
        "wf_VRAM_LEAK_TREND_title": "Monotonic VRAM growth (+{delta:.1f} MB over {dur:.1f}s)",
        "wf_VRAM_LEAK_TREND_detail": "Allocated GPU memory climbed steadily across samples (graph retention or cache leak).",
        "wf_VRAM_LEAK_TREND_fix": "Use `loss.item()` for logging, wrap eval in `torch.no_grad()`, and do not retain graph tensors in lists.",
        "wf_GPU_STARVATION_title": "GPU starved / sawtooth utilization (avg {avg_gpu}%, idle {idle_pct:.0f}% of window)",
        "wf_GPU_STARVATION_detail": "GPU is waiting on CPU data loading, host-device syncs, or tiny batches.",
        "wf_GPU_STARVATION_fix": "Increase DataLoader `num_workers`, enable `pin_memory=True` & `persistent_workers=True`, and avoid per-step `.item()`/`.cpu()`.",
        "wf_HOST_CPU_CONTENTION_title": "High host CPU load ({avg_cpu}%) with noisy neighbors",
        "wf_HOST_CPU_CONTENTION_detail": "Non-target processes consuming heavy CPU: {names}.",
        "wf_HOST_CPU_CONTENTION_fix": "Reduce competing CPU jobs or tune `num_workers` / `OMP_NUM_THREADS`.",
        "wf_DESKTOP_GRAPHICS_ONLY_title": "No Python/AI compute active (desktop/GUI GPU load avg {avg_gpu}%)",
        "wf_DESKTOP_GRAPHICS_ONLY_detail": "GPU spikes (peak {max_gpu:.0f}%) come from desktop GUI/wallpaper apps, not a training job.",
        "wf_DESKTOP_GRAPHICS_ONLY_fix": "Run `vramdoc scan` to inspect GUI consumers before starting training.",
        "wf_IDLE_GPU_NO_COMPUTE_title": "GPU stayed idle during watch window",
        "wf_IDLE_GPU_NO_COMPUTE_detail": "Max GPU utilization was {max_gpu:.0f}% (VRAM in use: {vram_end:.0f} MB).",
        "wf_IDLE_GPU_NO_COMPUTE_fix": "Run `vramdoc watch --pid <PID>` while a training script is running to catch bottlenecks.",
        "wf_IDLE_GPU_COMPUTE_title": "Compute process holds VRAM, but GPU stayed nearly idle",
        "wf_IDLE_GPU_COMPUTE_detail": "Max GPU utilization was {max_gpu:.0f}% (VRAM in use: {vram_end:.0f} MB).",
        "wf_IDLE_GPU_COMPUTE_fix": "Job may be blocked in CPU preprocessing, disk I/O, or deadlocked DDP.",
        "wf_HEALTHY_title": "GPU compute pipeline looks healthy (avg util {avg_gpu}%)",
        "wf_HEALTHY_detail": "No thermal throttling, memory leak trend, or severe GPU starvation detected.",
        "wf_HEALTHY_fix": "Keep running, or run `vramdoc fit` to check mixed-precision speedups.",
        "bench_title": "vramdoc bench — Empirical Hardware Ceilings",
        "bench_spinner": "Benchmarking GEMM TFLOPS, VRAM bandwidth, and PCIe H2D speed...",
        "bench_mode_quick": "quick",
        "bench_mode_std": "standard",
        "bench_summary": "{name} (SM {cc}, mode: {mode})\nVRAM Copy Bandwidth: {bw:.1f} GB/s  |  PCIe Pageable H2D: {page:.2f} GB/s  |  PCIe Pinned H2D: {pin:.2f} GB/s",
        "bench_table_title": "Measured Compute & Roofline Ridge Points",
        "col_precision": "Precision",
        "col_tflops": "GEMM Throughput",
        "col_ridge": "Roofline Ridge Point",
        "col_interp": "Interpretation",
        "bench_interp_low": "Compute-heavy ops easily saturate peak throughput",
        "bench_interp_high": "High Tensor Core peak; needs larger batch/tile to saturate compute",
        "fit_spinner": "Profiling PyTorch VRAM: {msg}",
        "fit_tldr_title": "TL;DR Summary",
        "fit_tldr_body": "Best choice: [bold green]{recipe}[/] with max safe batch={bs}, throughput [bold green]{tps:.1f} samples/s[/]{speed_note}, peak VRAM {res:.0f} MiB (within {budget:.0f} MiB safe limit).{accum_note}",
        "fit_tldr_oom": "Model exceeds safe physical VRAM ({budget:.0f} MiB) even at batch=1. Enable gradient checkpointing, shrink input size, or free background VRAM.",
        "fit_speed_vs_fp32": " ({x:.2f}x faster than FP32)",
        "fit_accum_note": "\nTo reach effective batch={target}, set gradient accumulation accum_steps={steps}.",
        "fit_header_title": "vramdoc fit — Training VRAM Diagnosis",
        "fit_header_line": "Model: {model} ({params:.2f}M params)  |  GPU: {gpu} ({total:.0f} MiB)\nFree VRAM: {free:.0f} MiB  |  Safe Budget ({headroom:.0f} MiB margin): {budget:.0f} MiB  |  Reclaimable: ~{reclaim:.0f} MiB",
        "fit_anat_title": "VRAM Anatomy (batch={bs}, recipe={recipe})",
        "col_component": "Component",
        "col_size": "Size",
        "col_share": "Share of Reserved",
        "anat_params": "Model Parameters + Buffers",
        "anat_grads": "Gradients",
        "anat_opt": "Optimizer States",
        "anat_act": "Forward Activations (est.)",
        "anat_frag": "Allocator Cache / Fragmentation",
        "anat_total": "Peak Reserved Total",
        "anat_alloc_note": "allocated {alloc:.1f} MiB",
        "fit_hotspot_title": "Top-{k} Activation Memory Hotspots (Single Forward)",
        "col_layer": "Layer",
        "col_type": "Type",
        "col_shape": "Output Shape",
        "col_out_size": "Output Size",
        "fit_matrix_title": "Safe Batch Size & Throughput Matrix",
        "col_recipe": "Recipe",
        "col_max_bs": "Max Safe Batch",
        "col_peak_res": "Peak Reserved",
        "col_step_ms": "Step Time",
        "col_tps": "Throughput",
        "col_recipe_note": "Bound",
        "note_capped": "Capped at --max-batch",
        "note_bound_budget": "Bound by safe budget",
        "note_bound_oom": "Bound by CUDA OOM",
        "note_bound_spill": "Stopped before WDDM RAM spill",
        "note_oom_b1": "Exceeds safe VRAM even at batch=1",
        "fit_rx_title": "Top Prescriptions",
        "rx_impact": "Impact: ",
        "rx_why": "Why: ",
        "rx_RECLAIM_title": "Reclaim ~{mb:.0f} MB VRAM before training",
        "rx_RECLAIM_impact": "+{mb:.0f} MB physical headroom",
        "rx_RECLAIM_detail": "Background GPU apps detected ({targets}); closing/pausing prevents WDDM spills.",
        "rx_AMP_title": "Switch from FP32 to {label}",
        "rx_AMP_impact": "Max safe batch {b0} -> {b1}, throughput {x:.2f}x ({t0:.1f} -> {t1:.1f} samples/s)",
        "rx_AMP_detail": "Tensor Cores + half precision shrink VRAM footprint and boost speed.",
        "rx_FIT_NON_FP32_title": "Use {label} to fit inside physical VRAM",
        "rx_FIT_NON_FP32_impact": "FP32 OOMs at batch=1; {label} safely runs batch={b1}",
        "rx_FIT_NON_FP32_detail": "FP32 exceeds safe physical VRAM; mixed precision or checkpointing is required.",
        "rx_ACCUM_title": "Use Gradient Accumulation (steps={steps}) for effective batch={target}",
        "rx_ACCUM_impact": "Train micro-batch={micro} x {steps} without OOM",
        "rx_ACCUM_detail": "Matches large-batch training dynamics inside your physical VRAM limit.",
        "rx_CKPT_title": "Activations use {pct:.0f}% of allocated VRAM -> use Gradient Checkpointing",
        "rx_CKPT_impact": "Trades ~20% compute for 40-60% activation VRAM savings{extra}",
        "rx_CKPT_detail": "Activations dominate tight VRAM; recomputing blocks in backward frees batch headroom.",
        "rx_CKPT_extra": " (unlocked max batch={bs})",
        "rx_FRAG_title": "High CUDA allocator fragmentation ({mb:.0f} MB gap)",
        "rx_FRAG_impact": "Reduces sudden OOMs from non-contiguous cached blocks",
        "rx_FRAG_detail": "Enable expandable segments and use `optimizer.zero_grad(set_to_none=True)`.",
        "rx_PINNED_title": "Enable pinned host memory in DataLoader",
        "rx_PINNED_impact": "Measured PCIe H2D {page:.1f} -> {pin:.1f} GB/s",
        "rx_PINNED_detail": "Pinned host memory significantly cuts host-to-GPU copy stalls.",
        "doctor_title": "vramdoc doctor — All-in-One GPU Checkup",
        "doctor_step_scan": "Step 1/2: Scanning GPU VRAM usage...",
        "doctor_step_watch": "Step 2/2: Watching live GPU telemetry (3s)...",
    },
}


def t(key: str, lang: str = "en", **kwargs) -> str:
    """Lookup localized string with safe fallback to English."""
    lang_norm = "zh" if lang == "zh" else "en"
    template = STRINGS.get(lang_norm, {}).get(key) or STRINGS["en"].get(key) or key
    if kwargs:
        try:
            return template.format(**kwargs)
        except Exception:
            return template
    return template


def get_process_hint(name: str, category: str, fallback_hint: str, dedicated_mb: float, suspected_zombie: bool, lang: str) -> str:
    """Return a clean localized hint for a process or grouped process."""
    if suspected_zombie:
        return t("hint_zombie", lang, mb=dedicated_mb)
    base = os.path.basename(name or "").strip().lower()
    if base in PROCESS_HINTS:
        return PROCESS_HINTS[base].get(lang, PROCESS_HINTS[base]["en"])
    if category == "system_essential":
        return t("hint_system", lang)
    if category == "ai_compute":
        return t("hint_ai", lang)
    if category == "other":
        return t("hint_other", lang)
    return fallback_hint
