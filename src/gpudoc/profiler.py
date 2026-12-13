"""PyTorch VRAM anatomy profiler, WDDM spill-aware batch finder, and optimization doctor."""

from __future__ import annotations

import gc
import inspect
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gpudoc.benchmark import HardwareBenchmark, load_cached_benchmark, run_benchmark
from gpudoc.scanner import ScanReport, get_current_process_shared_vram_mb, scan_gpu


@dataclass
class FitSpec:
    """Declarative specification of a PyTorch model workload to diagnose."""

    name: str
    model_fn: Callable[[], nn.Module]
    input_fn: Callable[[int, torch.device], Any]
    loss_fn: Optional[Callable[..., torch.Tensor]] = None
    optimizer_cls: type = torch.optim.AdamW
    optimizer_kwargs: dict[str, Any] = field(default_factory=lambda: {"lr": 1e-4})
    enable_checkpointing_fn: Optional[Callable[[nn.Module], bool]] = None


@dataclass
class LayerHotspot:
    """Activation memory hotspot for a single PyTorch module."""

    name: str
    module_type: str
    output_shape: str
    activation_mb: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MemoryAnatomy:
    """Detailed GPU VRAM breakdown for one training step."""

    batch_size: int
    recipe: str
    params_mb: float
    gradients_mb: float
    optimizer_mb: float
    activations_mb: float
    fragmentation_mb: float
    peak_allocated_mb: float
    peak_reserved_mb: float
    shared_spill_mb: float = 0.0
    hotspots: list[LayerHotspot] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["hotspots"] = [h.to_dict() for h in self.hotspots]
        return data


@dataclass
class RecipeResult:
    """Probed max safe batch size and throughput for one training recipe."""

    recipe: str
    label: str
    dtype_name: str
    grad_checkpoint: bool
    max_safe_batch: int
    peak_allocated_mb: float
    peak_reserved_mb: float
    step_time_ms: float
    samples_per_sec: float
    shared_spill_mb: float = 0.0
    status: str = "ok"
    note: str = ""
    bound_reason: str = "ok"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Prescription:
    """Actionable, ranked optimization recommendation with copy-paste code."""

    priority: str
    title: str
    impact: str
    detail: str
    snippet: str = ""
    code: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DiagnosisReport:
    """Complete gpudoc diagnosis output."""

    model_name: str
    param_count: int
    scan: ScanReport
    budget_mb: float
    headroom_mb: float
    target_effective_batch: int
    anatomy: Optional[MemoryAnatomy]
    recipes: list[RecipeResult] = field(default_factory=list)
    recommended_recipe: Optional[str] = None
    recommended_grad_accum: int = 1
    benchmark: Optional[HardwareBenchmark] = None
    prescriptions: list[Prescription] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "param_count": self.param_count,
            "scan": self.scan.to_dict(),
            "budget_mb": round(self.budget_mb, 1),
            "headroom_mb": round(self.headroom_mb, 1),
            "target_effective_batch": self.target_effective_batch,
            "anatomy": self.anatomy.to_dict() if self.anatomy else None,
            "recipes": [r.to_dict() for r in self.recipes],
            "recommended_recipe": self.recommended_recipe,
            "recommended_grad_accum": self.recommended_grad_accum,
            "benchmark": self.benchmark.to_dict() if self.benchmark else None,
            "prescriptions": [p.to_dict() for p in self.prescriptions],
        }


def _mib(num_bytes: float) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 2)


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _tensor_nbytes(obj: Any) -> int:
    seen: set[int] = set()

    def _walk(item: Any) -> int:
        if torch.is_tensor(item):
            ptr = item.data_ptr()
            if ptr in seen:
                return 0
            seen.add(ptr)
            return item.numel() * item.element_size()
        if isinstance(item, (tuple, list)):
            return sum(_walk(x) for x in item)
        if isinstance(item, dict):
            return sum(_walk(v) for v in item.values())
        return 0

    return _walk(obj)


def _describe_shape(obj: Any) -> str:
    if torch.is_tensor(obj):
        return str(tuple(obj.shape))
    if isinstance(obj, (tuple, list)) and obj:
        for item in obj:
            if torch.is_tensor(item):
                return str(tuple(item.shape))
    if isinstance(obj, dict):
        for v in obj.values():
            if torch.is_tensor(v):
                return str(tuple(v.shape))
    return "nested"


def _tensor_dict_bytes(tensors: list[torch.Tensor]) -> int:
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if t is None:
            continue
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


def _optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    tensors: list[torch.Tensor] = []
    for state in optimizer.state.values():
        if isinstance(state, dict):
            for v in state.values():
                if torch.is_tensor(v) and v.is_cuda:
                    tensors.append(v)
    return _tensor_dict_bytes(tensors)


def _default_enable_checkpointing(model: nn.Module) -> bool:
    for attr in ("set_gradient_checkpointing", "enable_gradient_checkpointing"):
        fn = getattr(model, attr, None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                if len(sig.parameters) >= 1:
                    fn(True)
                else:
                    fn()
                return True
            except Exception:
                pass
    fn = getattr(model, "gradient_checkpointing_enable", None)
    if callable(fn):
        try:
            fn()
            return True
        except Exception:
            pass
    return False


def _loss_expects_target(spec: FitSpec) -> bool:
    if spec.loss_fn is None:
        return False
    sig = inspect.signature(spec.loss_fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(params) >= 2


def _unpack_batch(raw_batch: Any, spec: Optional[FitSpec] = None) -> tuple[Any, Optional[Any]]:
    if isinstance(raw_batch, tuple) and len(raw_batch) == 2:
        if spec is not None and _loss_expects_target(spec):
            return raw_batch[0], raw_batch[1]
        if not (
            torch.is_tensor(raw_batch[0])
            and torch.is_tensor(raw_batch[1])
            and raw_batch[0].shape == raw_batch[1].shape
        ):
            return raw_batch[0], raw_batch[1]
    return raw_batch, None


def _forward_model(model: nn.Module, inputs: Any) -> Any:
    if isinstance(inputs, dict):
        return model(**inputs)
    if isinstance(inputs, tuple):
        return model(*inputs)
    return model(inputs)


def _compute_loss(
    spec: FitSpec,
    output: Any,
    target: Optional[Any],
    raw_batch: Any,
) -> torch.Tensor:
    if spec.loss_fn is not None:
        sig = inspect.signature(spec.loss_fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if len(params) >= 2 and target is not None:
            return spec.loss_fn(output, target)
        if len(params) >= 2 and isinstance(raw_batch, tuple) and len(raw_batch) == 2:
            return spec.loss_fn(output, raw_batch[1])
        return spec.loss_fn(output)

    if hasattr(output, "loss") and torch.is_tensor(output.loss):
        return output.loss
    if target is not None and torch.is_tensor(output):
        if torch.is_tensor(target) and target.dtype in (torch.int32, torch.int64):
            return F.cross_entropy(output.float().view(-1, output.shape[-1]), target.view(-1))
        if torch.is_tensor(target):
            return F.mse_loss(output.float(), target.float())
    if torch.is_tensor(output):
        return (output.float() ** 2).mean()
    if isinstance(output, (tuple, list)) and torch.is_tensor(output[0]):
        return (output[0].float() ** 2).mean()
    raise ValueError("Unable to infer scalar loss; please provide loss_fn in FitSpec.")


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "alloc" in msg and "failed" in msg


@dataclass
class _ProbeOutcome:
    ok: bool
    reason: str = "ok"
    params_mb: float = 0.0
    gradients_mb: float = 0.0
    optimizer_mb: float = 0.0
    activations_mb: float = 0.0
    fragmentation_mb: float = 0.0
    peak_allocated_mb: float = 0.0
    peak_reserved_mb: float = 0.0
    shared_spill_mb: float = 0.0
    step_time_ms: float = 0.0
    samples_per_sec: float = 0.0


def _probe_single_step(
    spec: FitSpec,
    batch_size: int,
    dtype: Optional[torch.dtype],
    use_grad_checkpoint: bool,
    device: torch.device,
    device_index: int,
    budget_mb: float,
    base_shared_mb: float,
    measure_steps: int = 3,
    spill_threshold_mb: float = 128.0,
) -> _ProbeOutcome:
    """Execute one isolated training probe; returns cleanly even on OOM."""
    model: Optional[nn.Module] = None
    optimizer: Optional[torch.optim.Optimizer] = None
    scaler: Optional[torch.amp.GradScaler] = None
    raw_batch: Any = None
    output: Any = None
    loss: Optional[torch.Tensor] = None

    use_amp = dtype in (torch.float16, torch.bfloat16)
    use_scaler = dtype == torch.float16

    try:
        torch.cuda.reset_peak_memory_stats(device)
        model = spec.model_fn().to(device)
        model.train()

        if use_grad_checkpoint:
            ckpt_fn = spec.enable_checkpointing_fn or _default_enable_checkpointing
            ckpt_fn(model)

        param_bytes = _tensor_dict_bytes([p for p in model.parameters() if p.is_cuda])
        buffer_bytes = _tensor_dict_bytes([b for b in model.buffers() if b.is_cuda])
        params_mb = _mib(param_bytes + buffer_bytes)

        optimizer = spec.optimizer_cls(model.parameters(), **spec.optimizer_kwargs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        def _run_one_step() -> tuple[float, float]:
            nonlocal raw_batch, output, loss
            optimizer.zero_grad(set_to_none=True)
            raw_batch = spec.input_fn(batch_size, device)
            inputs, target = _unpack_batch(raw_batch, spec=spec)
            pre_fwd_alloc = torch.cuda.memory_allocated(device)

            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                output = _forward_model(model, inputs)
                loss = _compute_loss(spec, output, target, raw_batch)

            post_fwd_alloc = torch.cuda.memory_allocated(device)
            activations_est_mb = max(0.0, _mib(post_fwd_alloc - pre_fwd_alloc))

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            grad_bytes = _tensor_dict_bytes(
                [p.grad for p in model.parameters() if p.grad is not None and p.grad.is_cuda]
            )
            raw_batch = None
            output = None
            loss = None
            return activations_est_mb, _mib(grad_bytes)

        # Warmup step initializes Adam/optimizer states and triggers peak allocation
        torch.cuda.reset_peak_memory_stats(device)
        act_mb, grad_mb = _run_one_step()
        torch.cuda.synchronize(device)

        opt_mb = _mib(_optimizer_state_bytes(optimizer))
        peak_alloc_mb = _mib(torch.cuda.max_memory_allocated(device))
        peak_res_mb = _mib(torch.cuda.max_memory_reserved(device))

        # Check Windows WDDM Shared GPU memory spill
        cur_shared_mb = get_current_process_shared_vram_mb(device_index=device_index)
        shared_delta = max(0.0, round(cur_shared_mb - base_shared_mb, 1))

        if peak_res_mb > budget_mb:
            return _ProbeOutcome(
                ok=False,
                reason="budget_exceeded",
                params_mb=params_mb,
                gradients_mb=grad_mb,
                optimizer_mb=opt_mb,
                activations_mb=act_mb,
                fragmentation_mb=max(0.0, round(peak_res_mb - peak_alloc_mb, 2)),
                peak_allocated_mb=peak_alloc_mb,
                peak_reserved_mb=peak_res_mb,
                shared_spill_mb=shared_delta,
            )

        if shared_delta > spill_threshold_mb:
            return _ProbeOutcome(
                ok=False,
                reason="wddm_shared_spill",
                params_mb=params_mb,
                gradients_mb=grad_mb,
                optimizer_mb=opt_mb,
                activations_mb=act_mb,
                fragmentation_mb=max(0.0, round(peak_res_mb - peak_alloc_mb, 2)),
                peak_allocated_mb=peak_alloc_mb,
                peak_reserved_mb=peak_res_mb,
                shared_spill_mb=shared_delta,
            )

        if measure_steps <= 0:
            resid_act = max(0.0, round(peak_alloc_mb - params_mb - grad_mb - opt_mb, 2))
            return _ProbeOutcome(
                ok=True,
                reason="ok",
                params_mb=params_mb,
                gradients_mb=grad_mb,
                optimizer_mb=opt_mb,
                activations_mb=round(max(act_mb, resid_act), 2),
                fragmentation_mb=max(0.0, round(peak_res_mb - peak_alloc_mb, 2)),
                peak_allocated_mb=peak_alloc_mb,
                peak_reserved_mb=peak_res_mb,
                shared_spill_mb=shared_delta,
                step_time_ms=0.0,
                samples_per_sec=0.0,
            )

        # Timed steps
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(measure_steps):
            act_mb, grad_mb = _run_one_step()
        end.record()
        torch.cuda.synchronize(device)

        step_ms = max(start.elapsed_time(end) / max(measure_steps, 1), 1e-3)
        samples_s = (batch_size * 1000.0) / step_ms

        peak_alloc_mb = _mib(torch.cuda.max_memory_allocated(device))
        peak_res_mb = _mib(torch.cuda.max_memory_reserved(device))

        cur_shared_after = get_current_process_shared_vram_mb(device_index=device_index)
        shared_delta = max(shared_delta, max(0.0, round(cur_shared_after - base_shared_mb, 1)))

        if peak_res_mb > budget_mb:
            return _ProbeOutcome(
                ok=False,
                reason="budget_exceeded",
                params_mb=params_mb,
                gradients_mb=grad_mb,
                optimizer_mb=opt_mb,
                activations_mb=act_mb,
                fragmentation_mb=max(0.0, round(peak_res_mb - peak_alloc_mb, 2)),
                peak_allocated_mb=peak_alloc_mb,
                peak_reserved_mb=peak_res_mb,
                shared_spill_mb=shared_delta,
            )

        if shared_delta > spill_threshold_mb:
            return _ProbeOutcome(
                ok=False,
                reason="wddm_shared_spill",
                params_mb=params_mb,
                gradients_mb=grad_mb,
                optimizer_mb=opt_mb,
                activations_mb=act_mb,
                fragmentation_mb=max(0.0, round(peak_res_mb - peak_alloc_mb, 2)),
                peak_allocated_mb=peak_alloc_mb,
                peak_reserved_mb=peak_res_mb,
                shared_spill_mb=shared_delta,
            )

        # Refine activation estimate using true peak if hook-free delta was smaller
        resid_act = max(0.0, round(peak_alloc_mb - params_mb - grad_mb - opt_mb, 2))
        effective_act_mb = max(act_mb, resid_act)

        return _ProbeOutcome(
            ok=True,
            reason="ok",
            params_mb=params_mb,
            gradients_mb=grad_mb,
            optimizer_mb=opt_mb,
            activations_mb=round(effective_act_mb, 2),
            fragmentation_mb=max(0.0, round(peak_res_mb - peak_alloc_mb, 2)),
            peak_allocated_mb=peak_alloc_mb,
            peak_reserved_mb=peak_res_mb,
            shared_spill_mb=shared_delta,
            step_time_ms=round(step_ms, 2),
            samples_per_sec=round(samples_s, 1),
        )
    except Exception as exc:
        if _is_oom_error(exc):
            return _ProbeOutcome(ok=False, reason="cuda_oom")
        raise
    finally:
        raw_batch = None
        output = None
        loss = None
        optimizer = None
        scaler = None
        model = None


def _run_probe(
    spec: FitSpec,
    batch_size: int,
    dtype: Optional[torch.dtype],
    use_grad_checkpoint: bool,
    device: torch.device,
    device_index: int,
    budget_mb: float,
    base_shared_mb: float,
    measure_steps: int = 3,
) -> _ProbeOutcome:
    """Wrapper ensuring full GC/VRAM cleanup outside the probe frame."""
    try:
        return _probe_single_step(
            spec=spec,
            batch_size=batch_size,
            dtype=dtype,
            use_grad_checkpoint=use_grad_checkpoint,
            device=device,
            device_index=device_index,
            budget_mb=budget_mb,
            base_shared_mb=base_shared_mb,
            measure_steps=measure_steps,
        )
    finally:
        _cleanup_cuda(device)


def _profile_layer_hotspots(
    spec: FitSpec,
    batch_size: int,
    dtype: Optional[torch.dtype],
    device: torch.device,
    top_k: int = 5,
) -> list[LayerHotspot]:
    """Identify top modules producing the largest forward activation tensors."""
    hotspots: list[LayerHotspot] = []
    handles: list[Any] = []
    use_amp = dtype in (torch.float16, torch.bfloat16)

    model: Optional[nn.Module] = None
    raw_batch: Any = None
    try:
        model = spec.model_fn().to(device)
        model.train()

        for mod_name, mod in model.named_modules():
            if not mod_name:
                continue
            # Profile leaf layers or standard attention/transformer blocks directly
            is_leaf = len(list(mod.children())) == 0
            if not is_leaf:
                continue

            def _make_hook(m_name: str, m_cls: str):
                def _hook(_module: nn.Module, _inp: Any, out: Any) -> None:
                    nbytes = _tensor_nbytes(out)
                    if nbytes > 0:
                        hotspots.append(
                            LayerHotspot(
                                name=m_name,
                                module_type=m_cls,
                                output_shape=_describe_shape(out),
                                activation_mb=_mib(nbytes),
                            )
                        )

                return _hook

            handles.append(mod.register_forward_hook(_make_hook(mod_name, mod.__class__.__name__)))

        raw_batch = spec.input_fn(batch_size, device)
        inputs, _ = _unpack_batch(raw_batch, spec=spec)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
            _ = _forward_model(model, inputs)
        torch.cuda.synchronize(device)
    except Exception:
        hotspots = []
    finally:
        for h in handles:
            h.remove()
        raw_batch = None
        model = None
        _cleanup_cuda(device)

    hotspots.sort(key=lambda h: h.activation_mb, reverse=True)
    return hotspots[:top_k]


def find_max_batch(
    spec: FitSpec,
    dtype: Optional[torch.dtype] = None,
    use_grad_checkpoint: bool = False,
    device_index: int = 0,
    budget_mb: Optional[float] = None,
    max_batch_size: int = 128,
    min_batch_size: int = 1,
    start_batch: int = 1,
    on_step: Optional[Callable[[int], None]] = None,
) -> tuple[int, Optional[_ProbeOutcome], str]:
    """Find maximum safe batch size via fast single-step probe + binary search."""
    device = torch.device(f"cuda:{device_index}")
    if budget_mb is None:
        free_b, _ = torch.cuda.mem_get_info(device)
        budget_mb = max(256.0, _mib(free_b) - 512.0)

    base_shared_mb = get_current_process_shared_vram_mb(device_index=device_index)

    best_bs = 0
    best_outcome: Optional[_ProbeOutcome] = None
    fail_reason = "ok"

    def _probe_fast(batch_val: int, steps: int = 0) -> _ProbeOutcome:
        if on_step is not None:
            on_step(batch_val)
        return _run_probe(
            spec=spec,
            batch_size=batch_val,
            dtype=dtype,
            use_grad_checkpoint=use_grad_checkpoint,
            device=device,
            device_index=device_index,
            budget_mb=budget_mb,
            base_shared_mb=base_shared_mb,
            measure_steps=steps,
        )

    # Phase 1: exponential ramp (if start_batch > 1 fails, fall back smoothly to min_batch_size)
    bs = max(min_batch_size, min(start_batch, max_batch_size))
    first_fail: Optional[int] = None
    if bs > min_batch_size:
        res_start = _probe_fast(bs, steps=0)
        if res_start.ok:
            best_bs = bs
            best_outcome = res_start
            bs = min(bs * 2, max_batch_size) if bs < max_batch_size else max_batch_size + 1
        else:
            bs = max(1, min_batch_size)

    while bs <= max_batch_size:
        res = _probe_fast(bs, steps=0)
        if res.ok:
            best_bs = bs
            best_outcome = res
            if bs == max_batch_size:
                break
            bs = min(bs * 2, max_batch_size)
        else:
            first_fail = bs
            fail_reason = res.reason
            break

    # Phase 2: binary search between best_bs and first_fail
    if first_fail is not None and best_bs > 0 and first_fail - best_bs > 1:
        lo = best_bs + 1
        hi = first_fail - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            res = _probe_fast(mid, steps=0)
            if res.ok:
                best_bs = mid
                best_outcome = res
                lo = mid + 1
            else:
                fail_reason = res.reason
                hi = mid - 1

    # Final clean timing measurement at best_bs; back off cleanly if multi-step caching exceeds budget
    while best_bs > 0:
        outcome = _probe_fast(best_bs, steps=3)
        if outcome.ok:
            best_outcome = outcome
            break
        fail_reason = outcome.reason
        best_bs -= 1
        best_outcome = None

    return best_bs, best_outcome, fail_reason


def _supports_checkpointing(spec: FitSpec) -> bool:
    if spec.enable_checkpointing_fn is not None:
        return True
    probe = spec.model_fn()
    supported = any(
        callable(getattr(probe, attr, None))
        for attr in (
            "set_gradient_checkpointing",
            "enable_gradient_checkpointing",
            "gradient_checkpointing_enable",
        )
    )
    del probe
    return supported


def _build_prescriptions(
    scan: ScanReport,
    anatomy: Optional[MemoryAnatomy],
    recipes: list[RecipeResult],
    target_effective_batch: int,
    benchmark: Optional[HardwareBenchmark],
    budget_mb: float = 10000.0,
) -> tuple[list[Prescription], Optional[str], int]:
    prescriptions: list[Prescription] = []

    # 1. Background VRAM assassins
    if scan.reclaimable_mb >= 120.0:
        high_names = [p.name for p in scan.processes if p.category == "reclaimable_high"]
        app_names = [p.name for p in scan.processes if p.category == "reclaimable_app"]
        targets = ", ".join(dict.fromkeys(high_names + app_names[:3]))
        prescriptions.append(
            Prescription(
                priority="P0" if scan.reclaimable_high_mb >= 50 else "P1",
                title=f"Reclaim ~{scan.reclaimable_mb:.0f} MB VRAM before training",
                impact=f"+{scan.reclaimable_mb:.0f} MB physical headroom",
                detail=f"Background GUI/GPU apps detected ({targets}). Closing or pausing them prevents silent WDDM spills.",
                code="RECLAIM",
                meta={"mb": scan.reclaimable_mb, "targets": targets},
            )
        )

    # Pick best non-checkpointing and overall best recipe
    valid = [r for r in recipes if r.max_safe_batch > 0 and r.status == "ok"]
    fp32 = next((r for r in valid if r.recipe == "fp32"), None)

    best_recipe: Optional[RecipeResult] = None
    if valid:
        # Prefer highest throughput; tie-break by larger max_safe_batch
        best_recipe = max(valid, key=lambda r: (r.samples_per_sec, r.max_safe_batch))

    if best_recipe and fp32 and best_recipe.recipe != "fp32":
        speedup = best_recipe.samples_per_sec / max(fp32.samples_per_sec, 1e-6)
        amp_dtype = "torch.bfloat16" if "bf16" in best_recipe.recipe else "torch.float16"
        prescriptions.append(
            Prescription(
                priority="P0",
                title=f"Switch from FP32 to {best_recipe.label}",
                impact=(
                    f"Max safe batch {fp32.max_safe_batch} -> {best_recipe.max_safe_batch}, "
                    f"throughput {speedup:.2f}x ({fp32.samples_per_sec:.1f} -> {best_recipe.samples_per_sec:.1f} samples/s)"
                ),
                detail="Tensor Cores + half-precision activations shrink VRAM footprint and boost compute throughput.",
                snippet=(
                    f'scaler = torch.amp.GradScaler("cuda", enabled=({amp_dtype == "torch.float16"}))\n'
                    f'with torch.amp.autocast("cuda", dtype={amp_dtype}):\n'
                    "    loss = criterion(model(x), y)"
                ),
                code="AMP",
                meta={
                    "label": best_recipe.label,
                    "b0": fp32.max_safe_batch,
                    "b1": best_recipe.max_safe_batch,
                    "x": speedup,
                    "t0": fp32.samples_per_sec,
                    "t1": best_recipe.samples_per_sec,
                },
            )
        )
    elif best_recipe and not fp32:
        prescriptions.append(
            Prescription(
                priority="P0",
                title=f"Use {best_recipe.label} to fit inside physical VRAM",
                impact=f"FP32 OOMs even at batch=1; {best_recipe.label} fits batch={best_recipe.max_safe_batch}",
                detail="FP32 exceeds your safe VRAM budget; mixed precision or gradient checkpointing is required.",
                code="FIT_NON_FP32",
                meta={"label": best_recipe.label, "b1": best_recipe.max_safe_batch},
            )
        )

    # 3. Gradient accumulation to hit target effective batch
    grad_accum = 1
    if best_recipe and best_recipe.max_safe_batch > 0:
        if target_effective_batch > best_recipe.max_safe_batch:
            grad_accum = (target_effective_batch + best_recipe.max_safe_batch - 1) // best_recipe.max_safe_batch
            micro_bs = max(1, target_effective_batch // grad_accum)
            prescriptions.append(
                Prescription(
                    priority="P1",
                    title=f"Use Gradient Accumulation (steps={grad_accum}) for effective batch={target_effective_batch}",
                    impact=f"Train with micro-batch={micro_bs} x {grad_accum} without OOM",
                    detail="Matches large-batch optimization dynamics while keeping peak VRAM inside your physical GPU limit.",
                    snippet=(
                        f"accum_steps = {grad_accum}\n"
                        "loss = loss / accum_steps\n"
                        "loss.backward()\n"
                        "if (step + 1) % accum_steps == 0:\n"
                        "    optimizer.step()\n"
                        "    optimizer.zero_grad(set_to_none=True)"
                    ),
                    code="ACCUM",
                    meta={"steps": grad_accum, "target": target_effective_batch, "micro": micro_bs},
                )
            )

    # 4. Activation dominance -> Gradient checkpointing (ONLY when VRAM is actually tight!)
    if anatomy and anatomy.peak_allocated_mb > 0:
        act_ratio = anatomy.activations_mb / anatomy.peak_allocated_mb
        frag_ratio = anatomy.fragmentation_mb / max(anatomy.peak_reserved_mb, 1.0)
        vram_tight = (
            anatomy.peak_reserved_mb >= 0.65 * budget_mb
            or fp32 is None
            or (best_recipe is not None and best_recipe.max_safe_batch < target_effective_batch)
        )
        if vram_tight and act_ratio >= 0.45:
            ckpt_recipe = next((r for r in valid if r.grad_checkpoint), None)
            extra = (
                f" (unlocked max batch={ckpt_recipe.max_safe_batch} in probe)"
                if ckpt_recipe
                else ""
            )
            prescriptions.append(
                Prescription(
                    priority="P1",
                    title=f"Activations consume {act_ratio * 100:.0f}% of allocated VRAM -> use Gradient Checkpointing",
                    impact=f"Trades ~20% extra compute for 40-60% activation VRAM reduction{extra}",
                    detail="Top activation layers dominate memory; recomputing forward blocks during backward frees large batch headroom.",
                    snippet="from torch.utils.checkpoint import checkpoint\ny = checkpoint(block, x, use_reentrant=False)",
                    code="CKPT",
                    meta={
                        "pct": act_ratio * 100.0,
                        "ckpt_bs": ckpt_recipe.max_safe_batch if ckpt_recipe else 0,
                    },
                )
            )
        if anatomy.peak_reserved_mb >= 0.60 * budget_mb and frag_ratio >= 0.15 and anatomy.fragmentation_mb >= 256.0:
            prescriptions.append(
                Prescription(
                    priority="P2",
                    title=f"High CUDA allocator fragmentation ({anatomy.fragmentation_mb:.0f} MB reserved gap)",
                    impact="Reduces sudden OOMs caused by non-contiguous cached blocks",
                    detail="Enable expandable allocator segments and release gradients with set_to_none=True.",
                    snippet='$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
                    code="FRAG",
                    meta={"mb": anatomy.fragmentation_mb},
                )
            )

    # 5. DataLoader PCIe pinned memory advice from Roofline benchmark
    if benchmark and benchmark.pcie_pinned_gbs > benchmark.pcie_pageable_gbs * 1.25:
        prescriptions.append(
            Prescription(
                priority="P2",
                title="Enable pinned host memory in DataLoader",
                impact=f"PCIe H2D bandwidth {benchmark.pcie_pageable_gbs:.1f} -> {benchmark.pcie_pinned_gbs:.1f} GB/s",
                detail="Measured pinned transfers are noticeably faster than pageable transfers on this system.",
                snippet="DataLoader(dataset, batch_size=..., pin_memory=True, num_workers=4, persistent_workers=True)",
                code="PINNED",
                meta={"page": benchmark.pcie_pageable_gbs, "pin": benchmark.pcie_pinned_gbs},
            )
        )

    return prescriptions, (best_recipe.recipe if best_recipe else None), grad_accum


def diagnose(
    spec_or_model_fn: FitSpec | Callable[[], nn.Module],
    input_fn: Optional[Callable[[int, torch.device], Any]] = None,
    loss_fn: Optional[Callable[..., torch.Tensor]] = None,
    name: str = "CustomModel",
    device_index: int = 0,
    target_effective_batch: int = 32,
    max_batch_size: int = 128,
    headroom_mb: float = 512.0,
    include_recipes: Optional[list[str]] = None,
    with_bench: bool = False,
    on_progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> DiagnosisReport:
    """Run full VRAM diagnosis, safe batch search, and optimization recommendations."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU is not available; gpudoc fit requires PyTorch with GPU support.")

    if isinstance(spec_or_model_fn, FitSpec):
        spec = spec_or_model_fn
    else:
        if input_fn is None:
            raise ValueError("input_fn is required when passing a model_fn callable.")
        spec = FitSpec(name=name, model_fn=spec_or_model_fn, input_fn=input_fn, loss_fn=loss_fn)

    def _prog(event: str, **kwargs: Any) -> None:
        if on_progress is not None:
            on_progress(event, kwargs)

    device = torch.device(f"cuda:{device_index}")
    _cleanup_cuda(device)

    _prog("scan")
    scan = scan_gpu(device_index=device_index)
    torch_free_b, _ = torch.cuda.mem_get_info(device)
    free_mb = min(scan.device.free_mb, _mib(torch_free_b)) if scan.device.free_mb > 0 else _mib(torch_free_b)
    budget_mb = max(256.0, round(free_mb - headroom_mb, 1))

    probe_model = spec.model_fn()
    param_count = sum(p.numel() for p in probe_model.parameters())
    has_ckpt = _supports_checkpointing(spec)
    del probe_model
    _cleanup_cuda(device)

    def _bf16_ok() -> bool:
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False

    bf16_ok = _bf16_ok()
    candidate_recipes: list[tuple[str, str, Optional[torch.dtype], bool]] = [
        ("fp32", "FP32 Baseline", None, False),
        ("amp_fp16", "AMP FP16 + Scaler", torch.float16, False),
    ]
    if bf16_ok:
        candidate_recipes.append(("amp_bf16", "AMP BF16", torch.bfloat16, False))
    if has_ckpt:
        ckpt_dtype = torch.bfloat16 if bf16_ok else torch.float16
        ckpt_label = "AMP BF16 + GradCkpt" if ckpt_dtype == torch.bfloat16 else "AMP FP16 + GradCkpt"
        candidate_recipes.append(("amp_ckpt", ckpt_label, ckpt_dtype, True))

    if include_recipes is not None:
        wanted = set(include_recipes)
        candidate_recipes = [r for r in candidate_recipes if r[0] in wanted]

    recipes: list[RecipeResult] = []
    outcomes_by_recipe: dict[str, tuple[int, Optional[_ProbeOutcome], Optional[torch.dtype], bool]] = {}

    fp32_hint_bs = 1
    for key, label, dtype, use_ckpt in candidate_recipes:
        start_bs = fp32_hint_bs if key != "fp32" else 1
        max_bs, outcome, fail_reason = find_max_batch(
            spec=spec,
            dtype=dtype,
            use_grad_checkpoint=use_ckpt,
            device_index=device_index,
            budget_mb=budget_mb,
            max_batch_size=max_batch_size,
            start_batch=start_bs,
            on_step=lambda cur_bs, _lbl=label: _prog("probe", label=_lbl, bs=cur_bs),
        )
        if key == "fp32" and max_bs > 1:
            fp32_hint_bs = max_bs
        outcomes_by_recipe[key] = (max_bs, outcome, dtype, use_ckpt)
        if max_bs == 0 or outcome is None:
            recipes.append(
                RecipeResult(
                    recipe=key,
                    label=label,
                    dtype_name="fp32" if dtype is None else str(dtype).replace("torch.", ""),
                    grad_checkpoint=use_ckpt,
                    max_safe_batch=0,
                    peak_allocated_mb=0.0,
                    peak_reserved_mb=0.0,
                    step_time_ms=0.0,
                    samples_per_sec=0.0,
                    status=fail_reason,
                    note="Exceeds safe physical VRAM even at batch=1",
                    bound_reason="oom_b1",
                )
            )
        else:
            bound_reason = "capped" if max_bs == max_batch_size else fail_reason
            note = "Capped at --max-batch" if max_bs == max_batch_size else f"Bound by {fail_reason}"
            recipes.append(
                RecipeResult(
                    recipe=key,
                    label=label,
                    dtype_name="fp32" if dtype is None else str(dtype).replace("torch.", ""),
                    grad_checkpoint=use_ckpt,
                    max_safe_batch=max_bs,
                    peak_allocated_mb=outcome.peak_allocated_mb,
                    peak_reserved_mb=outcome.peak_reserved_mb,
                    step_time_ms=outcome.step_time_ms,
                    samples_per_sec=outcome.samples_per_sec,
                    shared_spill_mb=outcome.shared_spill_mb,
                    status="ok",
                    note=note,
                    bound_reason=bound_reason,
                )
            )

    # Measure detailed MemoryAnatomy & LayerHotspots on the primary reference recipe
    # Prefer FP32 at its max safe batch (so user sees why FP32 hurts); fall back to best valid recipe.
    anatomy: Optional[MemoryAnatomy] = None
    ref_key = None
    for k in ("fp32", "amp_bf16", "amp_fp16", "amp_ckpt"):
        if k in outcomes_by_recipe and outcomes_by_recipe[k][0] > 0:
            ref_key = k
            break

    if ref_key is not None:
        _prog("hotspots")
        ref_bs, ref_out, ref_dtype, _ = outcomes_by_recipe[ref_key]
        if ref_out is not None:
            hotspots = _profile_layer_hotspots(
                spec=spec, batch_size=ref_bs, dtype=ref_dtype, device=device, top_k=5
            )
            anatomy = MemoryAnatomy(
                batch_size=ref_bs,
                recipe=ref_key,
                params_mb=ref_out.params_mb,
                gradients_mb=ref_out.gradients_mb,
                optimizer_mb=ref_out.optimizer_mb,
                activations_mb=ref_out.activations_mb,
                fragmentation_mb=ref_out.fragmentation_mb,
                peak_allocated_mb=ref_out.peak_allocated_mb,
                peak_reserved_mb=ref_out.peak_reserved_mb,
                shared_spill_mb=ref_out.shared_spill_mb,
                hotspots=hotspots,
            )

    benchmark = load_cached_benchmark(scan.device.name)
    if with_bench or benchmark is None:
        _prog("bench")
        try:
            benchmark = run_benchmark(device_index=device_index, quick=True, save_cache=True)
        except Exception:
            benchmark = None

    prescriptions, rec_recipe, rec_accum = _build_prescriptions(
        scan=scan,
        anatomy=anatomy,
        recipes=recipes,
        target_effective_batch=target_effective_batch,
        benchmark=benchmark,
        budget_mb=budget_mb,
    )

    return DiagnosisReport(
        model_name=spec.name,
        param_count=param_count,
        scan=scan,
        budget_mb=budget_mb,
        headroom_mb=headroom_mb,
        target_effective_batch=target_effective_batch,
        anatomy=anatomy,
        recipes=recipes,
        recommended_recipe=rec_recipe,
        recommended_grad_accum=rec_accum,
        benchmark=benchmark,
        prescriptions=prescriptions,
    )
