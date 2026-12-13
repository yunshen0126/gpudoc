"""Zero-download VRAM feasibility estimator (`gpudoc can-i-run`).

Estimates inference (FP16, INT8, Q4_K_M + max safe context) and fine-tuning
(Full BF16, LoRA BF16, QLoRA 4-bit) VRAM budgets from local/HuggingFace
``config.json`` (~2 KB) or built-in offline architecture presets.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from gpudoc.scanner import scan_gpu

_GB = 1024.0 ** 3


@dataclass
class ModelArchSpec:
    """Compact architectural descriptor sufficient for VRAM estimation."""

    name: str
    params_b: float
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int = 32768
    arch_type: str = "llm"  # llm | diffusion | audio
    source: str = "builtin"
    ollama_tag: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScenarioEstimate:
    """Estimated VRAM budget and feasibility for one execution scenario."""

    mode: str  # infer_fp16 | infer_int8 | infer_q4 | train_full | train_lora | train_qlora
    mode_label: str
    quant: str
    weights_gb: float
    kv_or_opt_gb: float
    activations_gb: float
    overhead_gb: float
    total_gb: float
    fits: bool
    margin_gb: float
    status: str  # OK | TIGHT | OOM
    max_context: Optional[int] = None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CanIRunReport:
    """Complete zero-download VRAM feasibility report."""

    model: ModelArchSpec
    gpu_name: str
    gpu_total_gb: float
    gpu_free_gb: float
    seq_len: int
    batch_size: int
    scenarios: list[ScenarioEstimate] = field(default_factory=list)
    max_q4_context: Optional[int] = None
    recommended_cmd: str = ""

    def to_dict(self) -> dict:
        return {
            "model": self.model.to_dict(),
            "gpu_name": self.gpu_name,
            "gpu_total_gb": round(self.gpu_total_gb, 2),
            "gpu_free_gb": round(self.gpu_free_gb, 2),
            "seq_len": self.seq_len,
            "batch_size": self.batch_size,
            "scenarios": [s.to_dict() for s in self.scenarios],
            "max_q4_context": self.max_q4_context,
            "recommended_cmd": self.recommended_cmd,
        }


BUILTIN_MODELS: dict[str, ModelArchSpec] = {
    "qwen2.5-1.5b": ModelArchSpec("Qwen2.5-1.5B", 1.54, 28, 1536, 12, 2, 8960, 151936, 32768, ollama_tag="qwen2.5:1.5b"),
    "qwen2.5-3b": ModelArchSpec("Qwen2.5-3B", 3.09, 36, 2048, 16, 2, 11008, 151936, 32768, ollama_tag="qwen2.5:3b"),
    "qwen2.5-7b": ModelArchSpec("Qwen2.5-7B", 7.62, 28, 3584, 28, 4, 18944, 152064, 131072, ollama_tag="qwen2.5:7b"),
    "qwen2.5-14b": ModelArchSpec("Qwen2.5-14B", 14.77, 48, 5120, 40, 8, 13824, 152064, 131072, ollama_tag="qwen2.5:14b"),
    "qwen2.5-32b": ModelArchSpec("Qwen2.5-32B", 32.76, 64, 5120, 40, 8, 27648, 152064, 131072, ollama_tag="qwen2.5:32b"),
    "qwen3-4b": ModelArchSpec("Qwen3-4B", 4.02, 36, 2560, 32, 8, 9728, 151936, 40960, ollama_tag="qwen3:4b"),
    "qwen3-8b": ModelArchSpec("Qwen3-8B", 8.19, 36, 4096, 32, 8, 12288, 151936, 40960, ollama_tag="qwen3:8b"),
    "qwen3-14b": ModelArchSpec("Qwen3-14B", 14.8, 40, 5120, 40, 8, 17408, 151936, 40960, ollama_tag="qwen3:14b"),
    "qwen3-32b": ModelArchSpec("Qwen3-32B", 32.8, 64, 5120, 64, 8, 25600, 151936, 40960, ollama_tag="qwen3:32b"),
    "qwen3-30b-a3b": ModelArchSpec("Qwen3-30B-A3B", 30.5, 48, 2048, 32, 4, 6144, 151936, 40960, ollama_tag="qwen3:30b"),
    "llama3.2-3b": ModelArchSpec("Llama-3.2-3B", 3.21, 28, 3072, 24, 8, 8192, 128256, 131072, ollama_tag="llama3.2:3b"),
    "llama3.1-8b": ModelArchSpec("Llama-3.1-8B", 8.03, 32, 4096, 32, 8, 14336, 128256, 131072, ollama_tag="llama3.1:8b"),
    "llama3.1-70b": ModelArchSpec("Llama-3.1-70B", 70.55, 80, 8192, 64, 8, 28672, 128256, 131072, ollama_tag="llama3.1:70b"),
    "deepseek-r1-7b": ModelArchSpec("DeepSeek-R1-Distill-Qwen-7B", 7.62, 28, 3584, 28, 4, 18944, 152064, 131072, ollama_tag="deepseek-r1:7b"),
    "deepseek-r1-8b": ModelArchSpec("DeepSeek-R1-0528-Qwen3-8B", 8.19, 36, 4096, 32, 8, 12288, 151936, 65536, ollama_tag="deepseek-r1:8b"),
    "deepseek-r1-14b": ModelArchSpec("DeepSeek-R1-Distill-Qwen-14B", 14.77, 48, 5120, 40, 8, 13824, 152064, 131072, ollama_tag="deepseek-r1:14b"),
    "deepseek-r1-32b": ModelArchSpec("DeepSeek-R1-Distill-Qwen-32B", 32.76, 64, 5120, 40, 8, 27648, 152064, 131072, ollama_tag="deepseek-r1:32b"),
    "deepseek-v3": ModelArchSpec("DeepSeek-V3 (671B MoE)", 671.0, 61, 7168, 128, 8, 18432, 129280, 131072, ollama_tag="deepseek-v3"),
    "mistral-7b": ModelArchSpec("Mistral-7B-v0.3", 7.25, 32, 4096, 32, 8, 14336, 32768, 32768, ollama_tag="mistral:7b"),
    "gemma2-9b": ModelArchSpec("Gemma-2-9B", 9.24, 42, 3584, 16, 8, 14336, 256000, 8192, ollama_tag="gemma2:9b"),
    "gemma3-4b": ModelArchSpec("Gemma-3-4B", 4.3, 34, 2560, 8, 4, 10240, 262208, 131072, ollama_tag="gemma3:4b"),
    "gemma3-12b": ModelArchSpec("Gemma-3-12B", 12.2, 48, 3840, 16, 8, 15360, 262208, 131072, ollama_tag="gemma3:12b"),
    "gemma3-27b": ModelArchSpec("Gemma-3-27B", 27.4, 62, 5376, 32, 16, 21504, 262208, 131072, ollama_tag="gemma3:27b"),
    "gpt2-small": ModelArchSpec("GPT-2-Small", 0.124, 12, 768, 12, 12, 3072, 50257, 1024),
    "sdxl": ModelArchSpec("Stable-Diffusion-XL", 3.5, 0, 2048, 0, 0, 0, 0, 77, arch_type="diffusion"),
    "flux.1-dev": ModelArchSpec("FLUX.1-dev", 12.0, 0, 4096, 0, 0, 0, 0, 512, arch_type="diffusion"),
    "wan2.1-14b": ModelArchSpec("Wan2.1-T2V-14B", 14.0, 0, 5120, 0, 0, 0, 0, 512, arch_type="diffusion"),
    "whisper-large-v3": ModelArchSpec("Whisper-large-v3", 1.55, 32, 1280, 20, 20, 5120, 51866, 1500, arch_type="audio"),
}

_ALIASES = {
    "qwen2.5:7b": "qwen2.5-7b",
    "qwen2.5:14b": "qwen2.5-14b",
    "qwen2.5:32b": "qwen2.5-32b",
    "qwen2.5:3b": "qwen2.5-3b",
    "qwen2.5:1.5b": "qwen2.5-1.5b",
    "qwen3:4b": "qwen3-4b",
    "qwen3:8b": "qwen3-8b",
    "qwen3:14b": "qwen3-14b",
    "qwen3:32b": "qwen3-32b",
    "qwen3:30b": "qwen3-30b-a3b",
    "qwen/qwen3-8b": "qwen3-8b",
    "qwen/qwen3-14b": "qwen3-14b",
    "qwen/qwen3-32b": "qwen3-32b",
    "qwen/qwen3-30b-a3b": "qwen3-30b-a3b",
    "qwen/qwen2.5-7b-instruct": "qwen2.5-7b",
    "qwen/qwen2.5-7b": "qwen2.5-7b",
    "qwen/qwen2.5-14b-instruct": "qwen2.5-14b",
    "llama3.1:8b": "llama3.1-8b",
    "meta-llama/llama-3.1-8b-instruct": "llama3.1-8b",
    "deepseek-r1:7b": "deepseek-r1-7b",
    "deepseek-r1:8b": "deepseek-r1-8b",
    "deepseek-r1:14b": "deepseek-r1-14b",
    "deepseek-r1:32b": "deepseek-r1-32b",
    "deepseek-ai/deepseek-v3": "deepseek-v3",
    "gemma3:4b": "gemma3-4b",
    "gemma3:12b": "gemma3-12b",
    "gemma3:27b": "gemma3-27b",
    "google/gemma-3-4b-it": "gemma3-4b",
    "google/gemma-3-12b-it": "gemma3-12b",
    "google/gemma-3-27b-it": "gemma3-27b",
    "wan2.1": "wan2.1-14b",
    "flux": "flux.1-dev",
    "flux1-dev": "flux.1-dev",
    "whisper": "whisper-large-v3",
}


def spec_from_hf_config(name: str, cfg: dict, source: str = "hf_config") -> ModelArchSpec:
    """Compute parameter count and GQA architecture from a HuggingFace ``config.json``."""
    if isinstance(cfg.get("text_config"), dict):
        cfg = {**cfg, **cfg["text_config"]}
    hidden = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model") or 4096)
    layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers") or 32)
    heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 32)
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    inter = int(cfg.get("intermediate_size") or cfg.get("n_inner") or (4 * hidden))
    vocab = int(cfg.get("vocab_size") or 32000)
    max_pos = int(cfg.get("max_position_embeddings") or cfg.get("n_positions") or 32768)

    head_dim = int(cfg.get("head_dim") or max(hidden // max(heads, 1), 1))
    # Approximate parameter count: embeddings + attention (Q,K,V,O) + SwiGLU MLP (3 projs) + norms + lm_head
    tied = bool(cfg.get("tie_word_embeddings", False))
    emb_params = vocab * hidden * (1 if tied else 2)
    attn_params = hidden * (heads * head_dim + 2 * kv_heads * head_dim + heads * head_dim)
    mlp_params = 3 * hidden * inter
    per_layer = attn_params + mlp_params + 2 * hidden
    total_params = emb_params + layers * per_layer + hidden
    params_b = round(total_params / 1e9, 2)

    return ModelArchSpec(
        name=name,
        params_b=params_b,
        num_layers=layers,
        hidden_size=hidden,
        num_heads=heads,
        num_kv_heads=kv_heads,
        intermediate_size=inter,
        vocab_size=vocab,
        max_position_embeddings=max_pos,
        arch_type="llm",
        source=source,
    )


def _match_builtin(query: str) -> Optional[ModelArchSpec]:
    key = query.strip().lower()
    if key in BUILTIN_MODELS:
        return BUILTIN_MODELS[key]
    if key in _ALIASES:
        return BUILTIN_MODELS[_ALIASES[key]]
    norm = key.replace(":", "-").replace("_", "-").replace("/", "-")
    for bkey, spec in sorted(BUILTIN_MODELS.items(), key=lambda kv: len(kv[0]), reverse=True):
        if norm == bkey or bkey in norm:
            return spec
    return None


def resolve_model_spec(model_query: str, allow_network: bool = True) -> ModelArchSpec:
    """Resolve a model name, local directory, or HuggingFace repo ID without downloading weights."""
    local_path = Path(model_query)
    if local_path.is_dir() and (local_path / "config.json").exists():
        cfg = json.loads((local_path / "config.json").read_text(encoding="utf-8"))
        return spec_from_hf_config(local_path.name, cfg, source="local_config.json")
    if local_path.is_file() and local_path.name == "config.json":
        cfg = json.loads(local_path.read_text(encoding="utf-8"))
        return spec_from_hf_config(local_path.parent.name, cfg, source="local_config.json")

    builtin = _match_builtin(model_query)

    if allow_network and "/" in model_query and not model_query.startswith(("http://", "https://")):
        hf_base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{hf_base}/{model_query.strip()}/resolve/main/config.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "gpudoc/0.3"})
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                cfg = json.loads(resp.read().decode("utf-8"))
                return spec_from_hf_config(model_query.strip(), cfg, source="hf_config.json")
        except Exception:
            if builtin is not None:
                return builtin

    if builtin is not None:
        return builtin

    raise ValueError(
        f"Unknown model '{model_query}'. Try a HuggingFace ID (e.g. Qwen/Qwen2.5-7B-Instruct), "
        f"local config.json path, or preset: {', '.join(sorted(BUILTIN_MODELS.keys()))}"
    )


def _classify_fit(total_gb: float, budget_gb: float) -> tuple[bool, float, str]:
    margin = round(budget_gb - total_gb, 2)
    if margin >= 0.8:
        return True, margin, "OK"
    if margin >= 0.0:
        return True, margin, "TIGHT"
    return False, margin, "OOM"


def _kv_cache_gb(spec: ModelArchSpec, seq_len: int, batch_size: int, bytes_per_elem: float = 2.0) -> float:
    if spec.num_layers <= 0 or spec.num_heads <= 0:
        return 0.0
    head_dim = spec.hidden_size / max(spec.num_heads, 1)
    kv_bytes = 2.0 * spec.num_layers * spec.num_kv_heads * head_dim * seq_len * batch_size * bytes_per_elem
    return round(kv_bytes / _GB, 2)


def _max_safe_q4_context(spec: ModelArchSpec, budget_gb: float, batch_size: int) -> Optional[int]:
    if spec.arch_type != "llm" or spec.num_layers <= 0 or spec.num_heads <= 0:
        return None
    fixed_gb = spec.params_b * 0.58 + 0.65
    avail_kv_gb = budget_gb - fixed_gb
    if avail_kv_gb <= 0.05:
        return 0
    head_dim = spec.hidden_size / max(spec.num_heads, 1)
    bytes_per_token = 2.0 * spec.num_layers * spec.num_kv_heads * head_dim * batch_size * 2.0
    max_toks = int((avail_kv_gb * _GB) / max(bytes_per_token, 1.0))
    # Cap at model's architectural context window and round down cleanly
    max_toks = min(max_toks, spec.max_position_embeddings)
    return max(0, (max_toks // 256) * 256)


def estimate_can_i_run(
    model_query: str,
    vram_gb: Optional[float] = None,
    seq_len: int = 2048,
    batch_size: int = 1,
    device_index: int = 0,
    allow_network: bool = True,
) -> CanIRunReport:
    """Estimate whether ``model_query`` fits on the user's GPU across inference & training modes."""
    spec = resolve_model_spec(model_query, allow_network=allow_network)

    if vram_gb is not None:
        gpu_name = f"Custom {vram_gb:.1f} GB GPU"
        total_gb = float(vram_gb)
        free_gb = max(0.5, total_gb - 0.5)
    else:
        scan = scan_gpu(device_index=device_index)
        if scan.device.total_mb <= 0.0:
            raise ValueError(
                "No GPU detected on this machine. Pass --vram-gb <GB> to simulate a target GPU "
                "(e.g. `gpudoc can qwen2.5-7b --vram-gb 12`)."
            )
        gpu_name = scan.device.name
        total_gb = round(scan.device.total_mb / 1024.0, 2)
        free_gb = round(scan.device.free_mb / 1024.0, 2)

    scenarios: list[ScenarioEstimate] = []
    max_q4_ctx: Optional[int] = None

    if spec.arch_type == "llm":
        kv_gb = _kv_cache_gb(spec, seq_len=seq_len, batch_size=batch_size, bytes_per_elem=2.0)
        infer_act = round(0.15 + 0.08 * batch_size * (seq_len / 2048.0), 2)
        overhead = 0.50

        # 1. Inference FP16
        w16 = round(spec.params_b * 2.0, 2)
        tot16 = round(w16 + kv_gb + infer_act + overhead, 2)
        fits, margin, st = _classify_fit(tot16, free_gb)
        scenarios.append(
            ScenarioEstimate("infer_fp16", "Inference FP16/BF16", "FP16", w16, kv_gb, infer_act, overhead, tot16, fits, margin, st)
        )

        # 2. Inference INT8
        w8 = round(spec.params_b * 1.05, 2)
        tot8 = round(w8 + kv_gb + infer_act + overhead, 2)
        fits, margin, st = _classify_fit(tot8, free_gb)
        scenarios.append(
            ScenarioEstimate("infer_int8", "Inference INT8", "INT8", w8, kv_gb, infer_act, overhead, tot8, fits, margin, st)
        )

        # 3. Inference Q4_K_M
        w4 = round(spec.params_b * 0.58, 2)
        tot4 = round(w4 + kv_gb + infer_act + overhead, 2)
        fits, margin, st = _classify_fit(tot4, free_gb)
        max_q4_ctx = _max_safe_q4_context(spec, free_gb, batch_size=batch_size)
        scenarios.append(
            ScenarioEstimate(
                "infer_q4",
                "Inference 4-bit (Q4)",
                "Q4_K_M",
                w4,
                kv_gb,
                infer_act,
                overhead,
                tot4,
                fits,
                margin,
                st,
                max_context=max_q4_ctx,
                note=f"max_ctx~{max_q4_ctx}" if max_q4_ctx is not None else "",
            )
        )

        # 4. QLoRA 4-bit + GradCkpt
        qlora_opt = round(spec.params_b * 0.03 * 8.0 + 0.4, 2)
        qlora_act = round(0.8 + (seq_len / 2048.0) * batch_size * 0.75, 2)
        tot_qlora = round(w4 + qlora_opt + qlora_act + overhead, 2)
        fits, margin, st = _classify_fit(tot_qlora, free_gb)
        scenarios.append(
            ScenarioEstimate("train_qlora", "QLoRA Fine-Tune (4-bit)", "NF4+Ckpt", w4, qlora_opt, qlora_act, overhead, tot_qlora, fits, margin, st)
        )

        # 5. LoRA BF16 + GradCkpt
        lora_opt = round(spec.params_b * 0.02 * 12.0 + 0.4, 2)
        tot_lora = round(w16 + lora_opt + qlora_act + overhead, 2)
        fits, margin, st = _classify_fit(tot_lora, free_gb)
        scenarios.append(
            ScenarioEstimate("train_lora", "LoRA Fine-Tune (BF16)", "BF16+Ckpt", w16, lora_opt, qlora_act, overhead, tot_lora, fits, margin, st)
        )

        # 6. Full Fine-Tune BF16 + AdamW (weights 2B + master 4B + grads 2B + m/v 8B)
        full_state = round(spec.params_b * 14.0, 2)
        full_act = round(1.5 + (seq_len / 2048.0) * batch_size * 1.8, 2)
        tot_full = round(w16 + full_state + full_act + overhead, 2)
        fits, margin, st = _classify_fit(tot_full, free_gb)
        scenarios.append(
            ScenarioEstimate("train_full", "Full Fine-Tune (AdamW)", "BF16+FP32", w16, full_state, full_act, overhead, tot_full, fits, margin, st)
        )
    else:
        # Diffusion / Audio specialized presets
        w16 = round(spec.params_b * 2.0, 2)
        act16 = 2.2 if spec.arch_type == "diffusion" else 0.8
        tot16 = round(w16 + 0.6 + act16 + 0.5, 2)
        fits, margin, st = _classify_fit(tot16, free_gb)
        scenarios.append(ScenarioEstimate("infer_fp16", "Inference FP16", "FP16", w16, 0.6, act16, 0.5, tot16, fits, margin, st))

        w8 = round(spec.params_b * 1.05, 2)
        tot8 = round(w8 + 0.5 + act16 * 0.75 + 0.5, 2)
        fits, margin, st = _classify_fit(tot8, free_gb)
        scenarios.append(ScenarioEstimate("infer_int8", "Inference FP8/INT8", "FP8", w8, 0.5, round(act16 * 0.75, 2), 0.5, tot8, fits, margin, st))

        w4 = round(spec.params_b * 0.58, 2)
        tot4 = round(w4 + 0.5 + act16 * 0.65 + 0.5, 2)
        fits, margin, st = _classify_fit(tot4, free_gb)
        scenarios.append(ScenarioEstimate("infer_q4", "Inference 4-bit (NF4)", "Q4", w4, 0.5, round(act16 * 0.65, 2), 0.5, tot4, fits, margin, st))

        tot_lora = round(w16 + 1.8 + act16 * 1.6 + 0.6, 2)
        fits, margin, st = _classify_fit(tot_lora, free_gb)
        scenarios.append(ScenarioEstimate("train_lora", "LoRA Fine-Tune (BF16+Ckpt)", "BF16", w16, 1.8, round(act16 * 1.6, 2), 0.6, tot_lora, fits, margin, st))

    # Build practical launch recommendation
    rec_cmd = ""
    if spec.ollama_tag and any(s.mode == "infer_q4" and s.fits for s in scenarios):
        rec_cmd = f"ollama run {spec.ollama_tag}"
    elif any(s.mode == "infer_fp16" and s.fits for s in scenarios):
        rec_cmd = f"FP16/BF16 fits directly ({spec.name})"
    elif any(s.mode == "train_qlora" and s.fits for s in scenarios):
        rec_cmd = "QLoRA (bitsandbytes 4-bit + gradient_checkpointing=True)"
    else:
        rec_cmd = "Offload layers to CPU RAM (--cpu-offload) or quantize to Q4/Q3"

    return CanIRunReport(
        model=spec,
        gpu_name=gpu_name,
        gpu_total_gb=total_gb,
        gpu_free_gb=free_gb,
        seq_len=seq_len,
        batch_size=batch_size,
        scenarios=scenarios,
        max_q4_context=max_q4_ctx,
        recommended_cmd=rec_cmd,
    )
