"""One-click optimal LLM launch planner & executor (`gpudoc launch`)."""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Optional

from gpudoc.booster import clean_vram
from gpudoc.estimator import estimate_can_i_run


@dataclass
class EngineLaunchPlan:
    engine: str  # ollama | llama-server | vllm
    quant: str
    context_len: int
    gpu_layers: str
    offload_pct: float
    command: list[str]
    command_str: str
    env_vars: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LaunchPlanReport:
    model_name: str
    params_b: float
    gpu_name: str
    total_vram_gb: float
    free_vram_gb: float
    usable_vram_gb: float
    boost_applied: bool
    selected_engine: str
    plans: list[EngineLaunchPlan] = field(default_factory=list)
    primary_plan: Optional[EngineLaunchPlan] = None
    exit_code: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "params_b": self.params_b,
            "gpu_name": self.gpu_name,
            "total_vram_gb": self.total_vram_gb,
            "free_vram_gb": self.free_vram_gb,
            "usable_vram_gb": self.usable_vram_gb,
            "boost_applied": self.boost_applied,
            "selected_engine": self.selected_engine,
            "plans": [p.to_dict() for p in self.plans],
            "primary_plan": self.primary_plan.to_dict() if self.primary_plan else None,
            "exit_code": self.exit_code,
        }


def _snap_context_len(max_safe_ctx: Optional[int], model_max: int, override: Optional[int]) -> int:
    if override is not None and override > 0:
        return min(override, model_max)
    if max_safe_ctx is None or max_safe_ctx <= 0:
        return min(2048, model_max)
    # Cap default optimal context at comfortable sweet spots to preserve speed & stability
    for bucket in (32768, 16384, 8192, 4096, 2048):
        if max_safe_ctx >= bucket:
            return min(bucket, model_max)
    return min(max(1024, max_safe_ctx), model_max)


def build_launch_plan(
    model_query: str,
    engine: str = "auto",
    vram_gb: Optional[float] = None,
    device_index: int = 0,
    boost: bool = False,
    allow_network: bool = True,
    ctx_override: Optional[int] = None,
    lang: str = "en",
) -> LaunchPlanReport:
    """Compute optimal quant, context size, layer offload, and flags across engines."""
    if boost and vram_gb is None:
        clean_vram(device_index=device_index, dry_run=False)

    est = estimate_can_i_run(
        model_query,
        vram_gb=vram_gb,
        seq_len=2048,
        batch_size=1,
        device_index=device_index,
        allow_network=allow_network,
    )
    spec = est.model
    usable_gb = max(1.0, round(est.gpu_free_gb, 2))
    total_gb = max(usable_gb, est.gpu_total_gb)

    scen_map = {s.mode: s for s in est.scenarios}
    fp16 = scen_map.get("infer_fp16")
    int8 = scen_map.get("infer_int8")
    q4 = scen_map.get("infer_q4")

    if fp16 and fp16.fits and fp16.margin_gb >= 1.0:
        best_quant = "FP16"
    elif int8 and int8.fits and int8.margin_gb >= 0.8:
        best_quant = "Q8_0"
    else:
        best_quant = "Q4_K_M"

    q4_weights = q4.weights_gb if q4 else round(spec.params_b * 0.58, 2)
    q4_fits = bool(q4 and q4.fits)
    ctx_len = _snap_context_len(est.max_q4_context, spec.max_position_embeddings, ctx_override)

    n_layers = max(1, int(spec.num_layers))
    is_zh = lang == "zh"
    if q4_fits or best_quant in ("FP16", "Q8_0"):
        ngl = n_layers + 1
        offload_pct = 100.0
        ngl_note = f"全部 {n_layers} 层常驻 GPU" if is_zh else f"All {n_layers} layers on GPU"
    else:
        # Reserve ~0.8 GB for CUDA runtime + minimal KV cache when splitting across PCIe/RAM
        budget_for_weights = max(0.5, usable_gb - 0.8)
        ratio = max(0.1, min(0.95, budget_for_weights / max(0.5, q4_weights)))
        ngl = max(1, min(n_layers - 1, int(round(n_layers * ratio))))
        offload_pct = round(100.0 * ngl / n_layers, 1)
        ctx_len = min(ctx_len, 4096)
        ngl_note = (
            f"部分 GPU 卸载（{ngl}/{n_layers} 层在 GPU，其余在内存）"
            if is_zh
            else f"Partial GPU offload ({ngl}/{n_layers} layers, rest in system RAM)"
        )

    ollama_tag = spec.ollama_tag or model_query.lower().replace("/", ":")
    ollama_env = {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "q8_0",
        "OLLAMA_CONTEXT_LENGTH": str(ctx_len),
    }
    ollama_cmd = ["ollama", "run", ollama_tag]
    ollama_plan = EngineLaunchPlan(
        engine="ollama",
        quant="Q4_K_M" if best_quant == "Q4_K_M" else best_quant,
        context_len=ctx_len,
        gpu_layers="auto" if offload_pct >= 100.0 else f"{ngl}/{n_layers}",
        offload_pct=offload_pct,
        command=ollama_cmd,
        command_str=shlex.join(ollama_cmd) if hasattr(shlex, "join") else " ".join(ollama_cmd),
        env_vars=ollama_env,
        notes=ngl_note,
    )

    gguf_name = f"{ollama_tag.replace(':', '-')}-Q4_K_M.gguf"
    llama_cmd = [
        "llama-server",
        "-m",
        gguf_name,
        "-ngl",
        str(ngl),
        "-c",
        str(ctx_len),
        "-fa",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
    ]
    llama_plan = EngineLaunchPlan(
        engine="llama-server",
        quant="Q4_K_M",
        context_len=ctx_len,
        gpu_layers=str(ngl),
        offload_pct=offload_pct,
        command=llama_cmd,
        command_str=" ".join(llama_cmd),
        env_vars={},
        notes=ngl_note,
    )

    gpu_util = round(min(0.92, max(0.65, (usable_gb - 0.5) / max(1.0, total_gb))), 2)
    vllm_cmd = [
        "vllm",
        "serve",
        model_query,
        "--max-model-len",
        str(ctx_len),
        "--gpu-memory-utilization",
        f"{gpu_util:.2f}",
    ]
    if best_quant != "FP16":
        vllm_cmd.extend(["--quantization", "bitsandbytes", "--load-format", "bitsandbytes"])
    vllm_plan = EngineLaunchPlan(
        engine="vllm",
        quant="FP16" if best_quant == "FP16" else "4bit-bnb",
        context_len=ctx_len,
        gpu_layers="all" if offload_pct >= 100.0 else ("CPU swap" if not is_zh else "内存分担"),
        offload_pct=offload_pct,
        command=vllm_cmd,
        command_str=" ".join(vllm_cmd),
        env_vars={},
        notes=(
            "vLLM 建议整模放入显存或加 `--cpu-offload-gb`"
            if is_zh
            else "vLLM requires model fit in VRAM or `--cpu-offload-gb`"
        ),
    )

    plans = [ollama_plan, llama_plan, vllm_plan]
    plan_by_engine = {p.engine: p for p in plans}

    chosen = engine.lower() if engine else "auto"
    if chosen == "auto":
        # Partial offload runs best via explicit llama-server -ngl; full fit prefers ollama when tag is known
        if offload_pct < 100.0:
            chosen = "llama-server"
        else:
            chosen = "ollama"
    primary = plan_by_engine.get(chosen, ollama_plan)

    return LaunchPlanReport(
        model_name=spec.name,
        params_b=spec.params_b,
        gpu_name=est.gpu_name,
        total_vram_gb=total_gb,
        free_vram_gb=est.gpu_free_gb,
        usable_vram_gb=usable_gb,
        boost_applied=boost,
        selected_engine=primary.engine,
        plans=plans,
        primary_plan=primary,
    )


def execute_launch_plan(report: LaunchPlanReport) -> int:
    """Execute the primary launch command with its tuned environment variables."""
    if report.primary_plan is None:
        raise ValueError("No launch plan available to execute.")
    env = os.environ.copy()
    env.update(report.primary_plan.env_vars)
    completed = subprocess.run(report.primary_plan.command, env=env)
    report.exit_code = int(completed.returncode)
    return int(completed.returncode)
