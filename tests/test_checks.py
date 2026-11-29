"""The data checks must catch the problems they exist for."""

from __future__ import annotations

import numpy as np

from uplift import checks, synth


def by_name(results):
    return {c.name: c for c in results}


def test_a_healthy_experiment_passes_the_checks_that_matter(world):
    df, _ = world
    got = by_name(checks.run(df, sample=True))
    for name in (
        "Columns",
        "No missing values",
        "Flags are 0 or 1",
        "Share who could get the ad",
        "Ad group and control group look alike",
        "Exposure only where the ad was allowed",
    ):
        assert got[name].status == "ok", got[name]
    assert checks.overall(list(got.values())) != "fail"


def test_an_experiment_that_was_not_random_is_caught():
    """The ad went to people with a high f0, not to a random group: any difference in visits could
    then be about those people. This is the check that guards the whole project."""
    df, _ = synth.make(40_000, seed=3, imbalance=2.0)
    got = by_name(checks.run(df, sample=True))
    assert got["Ad group and control group look alike"].status == "fail"
    assert checks.overall(list(got.values())) == "fail"


def test_chance_alone_in_a_small_sample_is_not_a_warning():
    """Two truly random groups still differ a little by luck, more so with fewer users. Thirty
    honest experiments of 10,000 users must raise no alarm."""
    for seed in range(30):
        df, _ = synth.make(10_000, seed=100 + seed)
        got = by_name(checks.run(df, sample=True))["Ad group and control group look alike"]
        assert got.status == "ok", (seed, got.detail)


def test_missing_values_are_caught(world):
    df, _ = world
    df = df.copy()
    df.loc[5, "f3"] = np.nan
    got = by_name(checks.run(df, sample=True))
    assert got["No missing values"].status == "fail" and "f3" in got["No missing values"].detail


def test_flags_that_are_not_0_or_1_are_caught_and_stop_the_checks(world):
    df, _ = world
    df = df.copy()
    df.loc[0, "visit"] = 2
    results = checks.run(df, sample=True)
    assert by_name(results)["Flags are 0 or 1"].status == "fail"
    assert results[-1].name == "Flags are 0 or 1"  # nothing after it can be trusted


def test_a_wrong_share_of_treated_users_is_caught():
    df, _ = synth.make(20_000, seed=3, treated_share=0.5)
    assert by_name(checks.run(df, sample=True))["Share who could get the ad"].status == "fail"


def test_exposure_in_the_control_group_is_reported(world):
    df, _ = world
    df = df.copy()
    control = df.index[df["treatment"] == 0][:3]
    df.loc[control, "exposure"] = 1
    got = by_name(checks.run(df, sample=True))["Exposure only where the ad was allowed"]
    assert got.status == "warn" and "3" in got.detail


def test_missing_columns_are_reported_at_once(world):
    df, _ = world
    results = checks.run(df.drop(columns=["exposure"]))
    assert len(results) == 1 and results[0].status == "fail" and "exposure" in results[0].detail


def test_a_different_number_of_users_than_the_published_file_fails(world):
    df, _ = world
    small = df.iloc[:5_000]
    assert by_name(checks.run(small, expected_rows=13_979_592))["Number of users"].status == "fail"
    assert (
        by_name(checks.run(small, expected_rows=13_979_592, sample=True))["Number of users"].status
        == "info"
    )
    assert by_name(checks.run(small, expected_rows=5_000))["Number of users"].status == "ok"
