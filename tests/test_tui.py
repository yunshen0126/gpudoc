"""Smoke test for `gpudoc ui --once`."""

from click.testing import CliRunner

from gpudoc.cli import main


def test_ui_once_renders_without_error():
    runner = CliRunner()
    res = runner.invoke(main, ["ui", "--once", "--lang", "zh"])
    assert res.exit_code == 0
    assert "gpudoc ui" in res.output


def test_ui_once_compact_footer_at_80_cols(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    runner = CliRunner()
    res = runner.invoke(main, ["ui", "--once", "--lang", "zh"])
    assert res.exit_code == 0
    assert "[q]" in res.output
