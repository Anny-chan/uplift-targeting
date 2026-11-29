"""Only a full run on the real data may put numbers in the README."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "readme_results", ROOT / "scripts" / "readme_results.py"
)
readme_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readme_results)

README = (
    "# Title\n\n## What I found\n\n"
    "<!-- RESULTS:START -->\nplaceholder\n<!-- RESULTS:END -->\n\n## Next\n"
)
FULL = {
    "meta": {
        "demo": False,
        "sample": False,
        "generated_at": "2026-11-30 10:00 UTC",
        "config_id": "abc123",
        "data": {"sha256": "f" * 64},
    }
}


def test_the_block_is_replaced_and_the_rest_is_untouched():
    got = readme_results.update(README, FULL, "### Website visit\n\n| a | b |\n")
    assert "placeholder" not in got
    assert "Full run on the real data, finished 2026-11-30 10:00 UTC" in got
    assert "`abc123`" in got and "`ffffffffffff`" in got
    assert got.startswith("# Title\n\n## What I found\n\n<!-- RESULTS:START -->")
    assert got.endswith("<!-- RESULTS:END -->\n\n## Next\n")


def test_running_it_twice_changes_nothing_more():
    once = readme_results.update(README, FULL, "### Website visit\n")
    assert readme_results.update(once, FULL, "### Website visit\n") == once


@pytest.mark.parametrize("flag", ["demo", "sample"])
def test_demo_and_sample_results_are_refused(flag):
    summary = {"meta": {**FULL["meta"], flag: True}}
    with pytest.raises(readme_results.ReadmeError, match="Only the full run"):
        readme_results.update(README, summary, "x")


def test_missing_markers_are_refused():
    with pytest.raises(readme_results.ReadmeError, match="exactly one"):
        readme_results.update("# no markers here", FULL, "x")


def test_the_command_reads_the_report_files(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "summary.json").write_text(
        '{"meta": {"demo": false, "sample": false, "generated_at": "now", "config_id": "c"}}'
    )
    (tmp_path / "reports" / "summary.md").write_text("### Website visit\n")
    (tmp_path / "README.md").write_text(README)
    assert readme_results.main([str(tmp_path)]) == 0
    assert "### Website visit" in (tmp_path / "README.md").read_text()
    assert readme_results.main([str(tmp_path / "missing")]) == 1


def test_the_real_readme_has_its_markers():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert text.count(readme_results.START) == 1 and text.count(readme_results.END) == 1
