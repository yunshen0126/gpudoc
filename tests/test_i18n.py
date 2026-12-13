"""Tests for vramdoc.i18n, process grouping, and visual rendering helpers."""

from vramdoc.i18n import STRINGS, detect_lang, t
from vramdoc.render import make_bar, make_sparkline
from vramdoc.scanner import ProcessVramInfo, group_processes


def test_i18n_keys_match_between_zh_and_en():
    en_keys = set(STRINGS["en"].keys())
    zh_keys = set(STRINGS["zh"].keys())
    assert en_keys == zh_keys
    assert detect_lang("zh") == "zh"
    assert detect_lang("en") == "en"
    assert "显存" in t("scan_title", "zh")
    assert "GPU" in t("scan_title", "en")


def test_group_processes_merges_same_name():
    procs = [
        ProcessVramInfo(101, "msedge.exe", 50.0, 2.0, "reclaimable_app", "edge", True),
        ProcessVramInfo(102, "msedge.exe", 30.0, 1.0, "reclaimable_app", "edge", True),
        ProcessVramInfo(201, "dwm.exe", 300.0, 5.0, "system_essential", "dwm", False),
    ]
    groups = group_processes(procs)
    assert len(groups) == 2
    assert groups[0].name == "dwm.exe" and groups[0].count == 1
    assert groups[1].name == "msedge.exe" and groups[1].count == 2
    assert groups[1].dedicated_mb == 80.0
    assert groups[1].pids == [101, 102]


def test_visual_bars_and_sparklines():
    bar = make_bar(0.5, width=10)
    assert "█████" in bar and "░░░░░" in bar
    spark = make_sparkline([0, 50, 100], max_val=100.0)
    assert len(spark) == 3 and spark[0] == "▁" and spark[-1] == "█"
