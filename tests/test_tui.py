"""Smoke test for `vramdoc ui --once`."""

from click.testing import CliRunner

from vramdoc.cli import main


def test_ui_once_renders_without_error():
    runner = CliRunner()
    res = runner.invoke(main, ["ui", "--once", "--lang", "zh"])
    assert res.exit_code == 0
    assert "vramdoc ui" in res.output
