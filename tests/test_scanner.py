"""Tests for gpudoc.scanner."""

from unittest.mock import patch

from gpudoc.scanner import (
    GpuDeviceInfo,
    ProcessVramInfo,
    _aggregate_pdh_samples,
    build_scan_tips,
    classify_process,
    is_suspected_zombie,
    parse_pdh_instance_name,
    scan_gpu,
)


def test_parse_pdh_instance_name():
    assert parse_pdh_instance_name("pid_1120_luid_0x00000000_0x0000FB14_phys_0") == (1120, 0)
    assert parse_pdh_instance_name("pid_9912_luid_0x00000000_0x0000AB12_phys_1") == (9912, 1)
    assert parse_pdh_instance_name("invalid_name") is None


def test_aggregate_pdh_samples_filters_phys_and_sums_per_pid():
    mib = 1024 * 1024
    ded = [
        ("pid_100_luid_0x0_0x1_phys_0", 50 * mib),
        ("pid_100_luid_0x0_0x2_phys_0", 25 * mib),
        ("pid_200_luid_0x0_0x1_phys_1", 99 * mib),
    ]
    shr = [
        ("pid_100_luid_0x0_0x1_phys_0", 10 * mib),
    ]
    res = _aggregate_pdh_samples(ded, shr, phys_index=0)
    assert res == {100: (75.0, 10.0)}


def test_classify_process_categories():
    cat, _, recl = classify_process("dwm.exe")
    assert cat == "system_essential"
    assert not recl

    cat, _, recl = classify_process("wallpaper64.exe")
    assert cat == "reclaimable_high"
    assert recl

    cat, _, recl = classify_process("WINWORD.EXE")
    assert cat == "reclaimable_app"
    assert recl

    cat, _, recl = classify_process("python.exe")
    assert cat == "ai_compute"
    assert not recl

    cat, _, recl = classify_process("GameViewerServer.exe")
    assert cat == "reclaimable_app"
    assert recl


def test_is_suspected_zombie():
    assert is_suspected_zombie("ai_compute", 2048.0, status="zombie")
    # Small Windows UWP suspended system apps must not be flagged as zombies
    assert not is_suspected_zombie("system_essential", 18.0, status="stopped")
    assert is_suspected_zombie(
        "ai_compute",
        4096.0,
        status="sleeping",
        cmdline="python -m ipykernel_launcher -f kernel.json",
        cpu_pct=0.0,
        gpu_utilization_pct=0.0,
    )
    assert not is_suspected_zombie(
        "ai_compute",
        4096.0,
        status="running",
        cmdline="python train.py",
        cpu_pct=45.0,
        gpu_utilization_pct=92.0,
    )


def test_build_scan_tips_detects_assassins_and_spill():
    dev = GpuDeviceInfo(
        index=0,
        name="RTX 3060",
        total_mb=12288,
        used_mb=2000,
        free_mb=10288,
        utilization_pct=35.0,
    )
    procs = [
        ProcessVramInfo(
            pid=10,
            name="wallpaper64.exe",
            dedicated_mb=90.0,
            shared_mb=10.0,
            category="reclaimable_high",
            hint="pause",
            reclaimable=True,
        ),
        ProcessVramInfo(
            pid=20,
            name="python.exe",
            dedicated_mb=8000.0,
            shared_mb=512.0,
            category="ai_compute",
            hint="train",
            reclaimable=False,
        ),
    ]
    tips = build_scan_tips(dev, procs)
    joined = " ".join(tips)
    assert "wallpaper64.exe" in joined
    assert "WDDM Shared GPU Memory" in joined


def test_scan_gpu_caps_wddm_overcommitted_reclaimable_mb():
    dev = GpuDeviceInfo(0, "RTX 3060", 12288.0, 1192.0, 11096.0, utilization_pct=5.0, driver_model="WDDM")
    procs = [
        ProcessVramInfo(
            pid=7064,
            name="GameViewerServer.exe",
            dedicated_mb=8260.3,
            shared_mb=0.0,
            category="reclaimable_app",
            hint="remote",
            reclaimable=True,
        ),
        ProcessVramInfo(
            pid=9912,
            name="wallpaper64.exe",
            dedicated_mb=88.9,
            shared_mb=0.6,
            category="reclaimable_high",
            hint="wallpaper",
            reclaimable=True,
        ),
    ]
    with (
        patch("gpudoc.scanner.get_gpu_count", return_value=1),
        patch("gpudoc.scanner.get_gpu_info", return_value=dev),
        patch("gpudoc.scanner.get_process_vram", return_value=procs),
    ):
        rep = scan_gpu(0)
        assert rep.reclaimable_mb <= rep.device.used_mb
        assert rep.reclaimable_mb == 1192.0
        assert rep.reclaimable_high_mb == 88.9
        tips_text = " ".join(rep.tips)
        assert "8260" not in tips_text
        assert "9074" not in tips_text
