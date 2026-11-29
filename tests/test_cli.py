"""The commands a person types."""

from __future__ import annotations

import json

import pytest

from uplift import data, synth
from uplift.cli import main


def _config(tmp_path, data_file, rows, sample=0):
    path = tmp_path / "config.toml"
    path.write_text(
        f"""
[data]
file = "{data_file}"
expected_rows = {rows}
sample_rows = {sample}
[split]
seeds = [1]
[models]
max_iter = 15
min_samples_leaf = 50
[evaluation]
ks = [0.1, 0.2, 0.3]
bootstrap = 5
placebo = 2
"""
    )
    return path


@pytest.fixture
def project(tmp_path):
    """A small made-up 'Criteo file' and a settings file that points at it."""
    df, _ = synth.make(20_000, seed=9)
    file = tmp_path / "users.csv.gz"
    df.to_csv(file, index=False, compression="gzip")
    return tmp_path, file, _config(tmp_path, file, len(df))


def test_run_writes_the_reports_and_records_where_the_data_came_from(project, capsys):
    tmp, file, cfg = project
    out = tmp / "reports"
    assert main(["--config", str(cfg), "run", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["meta"]["demo"] is False and summary["meta"]["sample"] is False
    assert summary["meta"]["data"]["sha256"] == data.sha256_of(file)
    assert "Criteo" in summary["meta"]["data"]["credit"]
    assert {"summary.json", "summary.md", "health.json"} <= {p.name for p in out.iterdir()}
    assert "Wrote" in capsys.readouterr().out


def test_a_sample_run_is_marked_as_a_sample(project):
    tmp, file, _ = project
    cfg = _config(tmp, file, 20_000, sample=15_000)
    out = tmp / "reports-sample"
    assert main(["--config", str(cfg), "run", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["meta"]["sample"] is True and summary["meta"]["users"] < 20_000


def test_check_reports_health_and_stops_at_problems(project, tmp_path_factory, capsys):
    tmp, _, cfg = project
    assert main(["--config", str(cfg), "check", "--out", str(tmp / "h")]) == 0
    assert json.loads((tmp / "h" / "health.json").read_text())["status"] in {"ok", "warn"}

    bad_dir = tmp_path_factory.mktemp("bad")
    df, _ = synth.make(20_000, seed=9, imbalance=2.0)
    bad_file = bad_dir / "bad.csv.gz"
    df.to_csv(bad_file, index=False, compression="gzip")
    bad_cfg = _config(bad_dir, bad_file, len(df))
    assert main(["--config", str(bad_cfg), "check", "--out", str(bad_dir / "h")]) == 1
    # a run on such data must refuse to train anything
    assert main(["--config", str(bad_cfg), "run", "--out", str(bad_dir / "r")]) == 1
    assert not (bad_dir / "r" / "summary.json").exists()
    assert "no model was trained" in capsys.readouterr().err


def test_problems_are_explained_not_dumped(tmp_path, capsys):
    cfg = _config(tmp_path, tmp_path / "missing.csv.gz", 100)
    assert main(["--config", str(cfg), "run", "--out", str(tmp_path / "r")]) == 2
    assert "python -m uplift download" in capsys.readouterr().err
    assert main(["--config", str(tmp_path / "none.toml"), "run"]) == 2
    assert "Cannot find the settings file" in capsys.readouterr().err
    assert main(["site", "--reports", str(tmp_path / "none"), "--out", str(tmp_path / "s")]) == 2


def test_site_builds_from_a_run(project):
    tmp, _, cfg = project
    main(["--config", str(cfg), "run", "--out", str(tmp / "reports")])
    assert main(["site", "--reports", str(tmp / "reports"), "--out", str(tmp / "site")]) == 0
    assert (tmp / "site" / "index.html").exists()


def test_the_demo_needs_no_download_and_says_it_is_made_up(tmp_path, capsys):
    assert main(["demo", "--rows", "20000", "--out", str(tmp_path / "demo")]) == 0
    summary = json.loads((tmp_path / "demo" / "reports" / "summary.json").read_text())
    assert summary["meta"]["demo"] is True and summary["meta"]["data"]["sha256"] is None
    assert "MADE-UP" in capsys.readouterr().out
    assert "Demo: every number" in (tmp_path / "demo" / "index.html").read_text()
