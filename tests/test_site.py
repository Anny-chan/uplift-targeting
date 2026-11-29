"""The web page: built from the results, one file, nothing fetched from anywhere else."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from importlib import resources

import pytest

from uplift import experiment, report, site


@pytest.fixture(scope="module")
def reports_dir(world, fast_cfg, tmp_path_factory):
    df, _ = world
    cfg = fast_cfg.with_overrides(seeds=(11,), bootstrap=10, placebo=2)
    summary = experiment.run(df.iloc[:30_000].reset_index(drop=True), cfg, say=lambda m: None)
    out = tmp_path_factory.mktemp("reports")
    report.write(summary, out)
    return out


def _html(reports_dir, tmp_path):
    index = site.build(reports_dir, tmp_path / "site")
    return index.read_text(encoding="utf-8")


def test_the_page_and_its_companions_are_written(reports_dir, tmp_path):
    index = site.build(reports_dir, tmp_path / "site")
    assert index.name == "index.html"
    assert (tmp_path / "site" / ".nojekyll").exists()
    assert json.loads((tmp_path / "site" / "summary.json").read_text()) == json.loads(
        (reports_dir / "summary.json").read_text()
    )
    html = index.read_text(encoding="utf-8")
    assert "Who should get the offer?" in html
    assert not re.search(r"/\*(STYLE|SCRIPT|DATA)\*/", html)  # every placeholder was filled


def test_the_page_makes_no_requests_to_other_sites(reports_dir, tmp_path):
    html = _html(reports_dir, tmp_path)
    for needle in (
        "<script src",
        "<link",
        "<img",
        "<iframe",
        "@import",
        "url(http",
        "fetch(",
        "XMLHttpRequest",
        "sendBeacon",
        "WebSocket",
        "import(",
    ):
        assert needle not in html, needle
    assert not re.search(r"""(src|href)=["']https?:""", html)


def test_a_string_in_the_results_cannot_break_out_of_the_page(reports_dir, tmp_path):
    evil = tmp_path / "reports"
    shutil.copytree(reports_dir, evil)
    summary = json.loads((evil / "summary.json").read_text())
    summary["meta"]["data"] = {"credit": "</script><script>alert(1)</script>"}
    (evil / "summary.json").write_text(json.dumps(summary))
    html = site.build(evil, tmp_path / "site").read_text(encoding="utf-8")
    assert html.count("</script>") == 2  # the data block and the page's own script, nothing more
    assert "alert(1)" in html  # still there as text, but as harmless data


def test_missing_or_broken_results_have_clear_messages(tmp_path):
    with pytest.raises(site.SiteError, match="python -m uplift"):
        site.build(tmp_path / "none", tmp_path / "site")
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "summary.json").write_text("{not json")
    with pytest.raises(site.SiteError, match="not valid JSON"):
        site.build(broken, tmp_path / "site")


def test_the_repository_link_follows_the_environment():
    assert site.repo_url({}) == "https://github.com/Anny-chan/uplift-targeting"
    assert site.repo_url({"GITHUB_REPOSITORY": "someone/else"}) == "https://github.com/someone/else"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_the_page_script_is_valid_javascript(tmp_path):
    source = resources.files("uplift").joinpath("assets", "page.js").read_text(encoding="utf-8")
    script = tmp_path / "page.js"
    script.write_text(source, encoding="utf-8")
    done = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
