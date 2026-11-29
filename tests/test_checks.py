"""The data checks must catch the problems they exist for."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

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


# --- Lines that describe a gap between the groups, so a reader can judge how much it matters ---

GUESS = "Can the features tell who could get the ad?"


def numbers(text):
    return [float(x) for x in re.findall(r"\d+\.\d+", text)]


def test_the_biggest_gaps_come_first_and_are_in_units_of_spread():
    rng = np.random.default_rng(0)
    n = 40_000
    t = rng.random(n) < 0.5
    df = pd.DataFrame(
        {
            "f0": rng.normal(size=n),
            "f1": rng.normal(size=n) + 0.5 * t,
            "f2": rng.normal(size=n) + 0.1 * t,
        }
    )
    gaps = checks.group_gaps(df, ["f0", "f1", "f2"], t)
    assert [name for name, _ in gaps] == ["f1", "f2", "f0"]
    assert gaps[0][1] == pytest.approx(0.5, abs=0.03)
    assert checks.group_gaps(df, ["f0"], np.ones(n, dtype=bool)) == []  # nobody to compare with


def test_the_gap_line_names_the_three_biggest_features(world):
    df, _ = world
    detail = by_name(checks.run(df, sample=True))["Ad group and control group look alike"].detail
    assert re.search(
        r"largest differences between the two groups: (f\d+ \d\.\d+(, )?){3}\.", detail
    )


def test_share_by_value_for_a_feature_with_two_values():
    n = 10_000
    half = n // 2
    df = pd.DataFrame({"f3": np.repeat([10.06, 13.19], half)})
    t = np.concatenate([np.arange(half) % 10 < 8, np.arange(half) % 10 < 9])  # 80% and 90%
    got = checks.ad_share_by_value(df, "f3", t)
    assert got.status == "info" and got.name.endswith("across f3")
    assert "10.06 0.800" in got.detail and "13.19 0.900" in got.detail


def test_share_by_value_for_a_feature_with_many_values_uses_tenths():
    rng = np.random.default_rng(1)
    n = 50_000
    x = rng.normal(size=n)
    t = rng.random(n) < 1 / (1 + np.exp(-(1.5 + x)))  # the higher the value, the likelier the ad
    got = checks.ad_share_by_value(pd.DataFrame({"f0": x}), "f0", t)
    shares = numbers(got.detail)
    assert len(shares) == 10 and shares == sorted(shares) and shares[-1] - shares[0] > 0.2


def test_the_features_cannot_tell_a_fair_experiment_apart(world):
    df, _ = world
    got = by_name(checks.run(df, sample=True))[GUESS]
    assert got.status == "info"
    assert 0.48 < numbers(got.detail)[0] < 0.52


def test_the_features_can_tell_an_unfair_experiment_apart():
    df, _ = synth.make(40_000, seed=3, imbalance=2.0)
    got = by_name(checks.run(df, sample=True))[GUESS]
    assert numbers(got.detail)[0] > 0.8
    across = [c.name for c in checks.run(df, sample=True) if ", across " in c.name]
    assert across == ["Share who could get the ad, across f0"]


def test_guessing_is_skipped_when_a_group_is_too_small(world):
    df, _ = world
    t = np.zeros(len(df), dtype=bool)
    t[:10] = True
    got = checks.guess_the_group(df, checks.feature_columns(df.columns), t)
    assert got.status == "info" and "not enough users" in got.detail
