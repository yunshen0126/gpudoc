"""Tests for gpudoc.exporter (dark geek SVG report cards)."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace

from gpudoc.benchmark import HardwareBenchmark, PrecisionBench
from gpudoc.estimator import estimate_can_i_run
from gpudoc.exporter import export_bench_svg, export_can_i_run_svg, export_fit_svg
from gpudoc.scanner import GpuDeviceInfo, ScanReport


def test_export_all_svg_cards_valid_xml(tmp_path):
    cir = estimate_can_i_run("qwen2.5-7b", vram_gb=12.0, allow_network=False)
    p1 = export_can_i_run_svg(cir, tmp_path / "cir.svg")
    assert p1.exists()
    root1 = ET.fromstring(p1.read_text(encoding="utf-8"))
    assert root1.tag.endswith("svg")

    bench = HardwareBenchmark(
        device_name="RTX 3060",
        compute_capability="8.6",
        vram_bw_gbs=285.8,
        pcie_pageable_gbs=10.65,
        pcie_pinned_gbs=23.80,
        precisions=[PrecisionBench("fp32", 6.56, 23.0), PrecisionBench("fp16", 21.43, 75.0)],
    )
    p2 = export_bench_svg(bench, tmp_path / "bench.svg")
    assert p2.exists()
    root2 = ET.fromstring(p2.read_text(encoding="utf-8"))
    assert root2.tag.endswith("svg")

    dev = GpuDeviceInfo(0, "RTX 3060", 12288, 1000, 11288)
    diag = SimpleNamespace(
        model_name="GPT-2",
        param_count=124_000_000,
        scan=ScanReport(device=dev),
        budget_mb=10700.0,
        headroom_mb=512.0,
        target_effective_batch=32,
        anatomy=SimpleNamespace(
            batch_size=11,
            recipe="fp32",
            params_mb=620,
            gradients_mb=620,
            optimizer_mb=1240,
            activations_mb=7134,
            fragmentation_mb=1071,
            peak_allocated_mb=9616,
            peak_reserved_mb=10688,
            hotspots=[SimpleNamespace(name="head", module_type="Linear", output_shape="(11,512,50257)", activation_mb=1079.7)],
        ),
        recipes=[
            SimpleNamespace(
                recipe="fp32",
                label="FP32",
                precision="fp32",
                grad_checkpointing=False,
                max_safe_batch=11,
                peak_allocated_mb=9600,
                peak_reserved_mb=10688,
                step_time_ms=984.0,
                samples_per_sec=11.2,
            ),
            SimpleNamespace(
                recipe="amp_bf16",
                label="AMP BF16",
                precision="bfloat16",
                grad_checkpointing=False,
                max_safe_batch=15,
                peak_allocated_mb=9200,
                peak_reserved_mb=10284,
                step_time_ms=538.9,
                samples_per_sec=27.8,
            ),
        ],
        recommended_recipe="amp_bf16",
    )
    p3 = export_fit_svg(diag, tmp_path / "fit.svg")
    assert p3.exists()
    root3 = ET.fromstring(p3.read_text(encoding="utf-8"))
    assert root3.tag.endswith("svg")
