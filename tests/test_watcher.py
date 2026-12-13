"""Tests for vramdoc.watcher."""

from vramdoc.watcher import HostContender, WatchSample, analyze_watch_samples, watch_gpu


def _make_samples(utils, vram_vals, throttles=None, host_cpu=20.0):
    samples = []
    for i, (u, v) in enumerate(zip(utils, vram_vals)):
        th = throttles[i] if throttles else []
        samples.append(
            WatchSample(
                t_sec=i * 0.5,
                gpu_util_pct=u,
                mem_util_pct=40.0,
                vram_used_mb=v,
                temp_c=65.0,
                power_w=120.0,
                sm_clock_mhz=1777,
                host_cpu_pct=host_cpu,
                host_ram_pct=50.0,
                throttle_reasons=th,
                pid_shared_mb=0.0,
            )
        )
    return samples


def test_analyze_detects_starvation_and_leak():
    samples = _make_samples(
        utils=[5.0, 80.0, 5.0, 10.0, 75.0, 5.0, 0.0, 60.0],
        vram_vals=[2000.0, 2020.0, 2040.0, 2060.0, 2080.0, 2100.0, 2120.0, 2140.0],
    )
    rep = analyze_watch_samples(0, "RTX 3060", 4.0, 1234, samples, [])
    codes = {f.code for f in rep.findings}
    assert "GPU_STARVATION" in codes
    assert "VRAM_LEAK_TREND" in codes


def test_analyze_detects_thermal_and_cpu_contention():
    samples = _make_samples(
        utils=[90.0, 92.0, 88.0, 91.0],
        vram_vals=[4000.0, 4000.0, 4000.0, 4000.0],
        throttles=[["HW_THERMAL_SLOWDOWN"], [], ["SW_THERMAL_SLOWDOWN"], []],
        host_cpu=95.0,
    )
    contenders = [HostContender(pid=777, name="tar", username="alice", cpu_pct=65.0)]
    rep = analyze_watch_samples(0, "A100", 2.0, 999, samples, contenders)
    codes = {f.code for f in rep.findings}
    assert "THERMAL_THROTTLE" in codes
    assert "HOST_CPU_CONTENTION" in codes


def test_analyze_healthy():
    samples = _make_samples(
        utils=[94.0, 96.0, 92.0, 95.0],
        vram_vals=[6000.0, 6000.0, 6000.0, 6000.0],
    )
    rep = analyze_watch_samples(0, "RTX 3060", 2.0, None, samples, [])
    codes = {f.code for f in rep.findings}
    assert "HEALTHY" in codes


def test_analyze_desktop_only_does_not_false_alert_starvation():
    samples = _make_samples(
        utils=[9.0, 35.0, 12.0, 28.0],
        vram_vals=[1670.0, 1672.0, 1671.0, 1673.0],
    )
    rep = analyze_watch_samples(0, "RTX 3060", 2.0, None, samples, [], has_compute_process=False)
    codes = {f.code for f in rep.findings}
    assert "DESKTOP_GRAPHICS_ONLY" in codes
    assert "GPU_STARVATION" not in codes


def test_watch_gpu_live_smoke():
    rep = watch_gpu(device_index=0, duration=0.8, interval=0.3)
    assert rep.sample_count >= 2
    assert len(rep.findings) >= 1
