"""Writing results to disk."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from uplift import experiment, report


@pytest.fixture(scope="module")
def small_summary(world, fast_cfg):
    df, _ = world
    cfg = fast_cfg.with_overrides(seeds=(11,), bootstrap=10, placebo=2)
    return experiment.run(df.iloc[:30_000].reset_index(drop=True), cfg, say=lambda m: None)


def test_numpy_numbers_become_plain_json():
    got = report.jsonable(
        {"a": np.float32(0.5), "b": np.arange(3), "c": (np.int64(2), np.bool_(True)), 4: "x"}
    )
    assert got == {"a": 0.5, "b": [0, 1, 2], "c": [2, True], "4": "x"}
    json.dumps(got, allow_nan=False)


def test_nan_and_infinity_become_null_because_json_has_neither():
    got = report.jsonable({"nan": math.nan, "inf": np.inf, "arr": np.array([1.0, np.nan])})
    assert got == {"nan": None, "inf": None, "arr": [1.0, None]}


def test_numbers_keep_seven_significant_digits():
    assert report.jsonable(0.123456789012) == 0.1234568
    assert report.jsonable(123456789.0) == 123456800.0


def test_writing_leaves_no_half_written_files(tmp_path):
    target = tmp_path / "deep" / "x.json"
    report.atomic_write(target, "hello")
    assert target.read_text() == "hello"
    assert [p.name for p in target.parent.iterdir()] == ["x.json"]


def test_the_three_report_files(small_summary, tmp_path):
    files = report.write(small_summary, tmp_path / "reports")
    assert [f.name for f in files] == ["summary.json", "summary.md", "health.json"]
    summary = json.loads(files[0].read_text())
    assert summary["meta"]["config_id"] == small_summary["meta"]["config_id"]
    text = files[1].read_text()
    assert "Random order" in text and text.count("(winner)") == 2  # one per outcome
    assert "Website visit" in text and "Purchase" in text
    assert json.loads(files[2].read_text()) == summary["meta"].get(
        "health", {"status": "unknown", "checks": []}
    )


def test_numbers_the_data_could_not_give_show_as_n_a_not_a_crash(small_summary):
    """In a small or odd sample some scores come out as 'no answer' (null in the JSON). Writing the
    report must cope with that. (This was a real bug found by the command-line tests.)"""
    clean = report.jsonable(small_summary)
    for o in clean["outcomes"].values():
        for r in o["results"].values():
            r["placebo"].update(real=None, shuffled_mean=None, shuffled_largest=None)
            r["qini"]["value"] = None
    text = report.markdown(clean)
    assert "n/a" in text and "shuffled n/a (largest n/a) vs real n/a" in text


def test_the_winner_is_compared_with_the_shortcut_in_the_report(small_summary):
    clean = report.jsonable(small_summary)
    clean["outcomes"]["visit"]["winner"] = "t_learner"
    text = report.markdown(clean)
    assert "Winner minus the shortcut (Likely visitors), Qini score on the test users: " in text
    clean["outcomes"]["visit"]["winner"] = "response"
    assert (
        "Winner minus the shortcut (Likely visitors)"
        not in report.markdown(clean).split("### Purchase")[0]
    )


def test_the_weighted_recheck_is_in_the_report(small_summary):
    text = report.markdown(report.jsonable(small_summary))
    assert text.count("Re-check with weights that even out small gaps") == 2  # one per outcome
    assert "methods in the same order: " in text and "conclusions hold: " in text
