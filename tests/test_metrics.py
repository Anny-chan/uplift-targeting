"""Does the scoring measure what it says it measures?

The scoring is the part of this project most worth distrusting, so these tests check it against
slow, obvious calculations and against worlds where the right answer is known.
"""

from __future__ import annotations

import numpy as np
import pytest

from uplift import metrics, synth


def _brute_force_gain(order, t, y, n_slices=metrics.K):
    """The slow way: for every 1% cut, pick the top users and compare the two groups directly."""
    edges = metrics.edges(len(order))
    out = [0.0]
    for end in edges[1:]:
        top = order[:end]
        treated, control = top[t[top] == 1], top[t[top] == 0]
        rate_t = y[treated].mean() if len(treated) else 0.0
        rate_c = y[control].mean() if len(control) else 0.0
        out.append((rate_t - rate_c) * len(top))
    return np.array(out)


def test_gain_by_hand():
    """Three slices of 20 users, worked out on paper: the extra outcomes are 8, then 10, then 10."""
    c = metrics.Counts(
        n_t=np.array([10.0, 10, 10]),
        n_c=np.array([10.0, 10, 10]),
        y_t=np.array([5.0, 3, 1]),
        y_c=np.array([1.0, 2, 1]),
    )
    assert metrics.gain(c) == pytest.approx([0, 8, 10, 10])


def test_gain_curve_matches_the_slow_calculation():
    rng = np.random.default_rng(0)
    n = 6_000
    t = (rng.random(n) < 0.5).astype(np.int8)
    score = rng.standard_normal(n)
    y = (rng.random(n) < 0.1 + 0.1 * t * (score > 0)).astype(np.int8)
    order = metrics.rank(score, seed=1)
    fast = metrics.gain(metrics.Ranked(order, t, y).counts())
    assert fast == pytest.approx(_brute_force_gain(order, t, y), abs=1e-9)


def test_random_order_finds_nothing(world):
    df, _ = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    scores = []
    for seed in range(6):
        random_score = np.random.default_rng(seed).standard_normal(len(df))
        got = metrics.evaluate({"random": random_score}, t, y, ks=(0.2,), seed=seed)
        scores.append(got["methods"]["random"]["qini"]["value"])
    assert abs(np.mean(scores)) < 0.05
    assert max(abs(s) for s in scores) < 0.15


def test_knowing_the_truth_scores_best(world):
    """Ranking by the true effect must beat ranking by 'who would visit anyway', which must beat
    random. If this ever fails, either the metric or the made-up world is broken."""
    df, truth = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    scores = {
        "truth": truth.tau,
        "response": truth.p0 + truth.tau,
        "random": np.random.default_rng(1).standard_normal(len(df)),
    }
    got = metrics.evaluate(scores, t, y, ks=(0.2,), seed=1)["methods"]
    q = {m: got[m]["qini"]["value"] for m in scores}
    assert q["truth"] > 0.3
    assert q["truth"] > q["response"] + 0.2
    assert q["response"] > q["random"] - 0.05


def test_only_the_order_matters(world):
    """Stretching the scores (a different scale, same order) must not change anything."""
    df, truth = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    a = metrics.evaluate({"m": truth.tau}, t, y, ks=(0.2,), seed=3)["methods"]["m"]
    b = metrics.evaluate({"m": 5 * truth.tau + 7}, t, y, ks=(0.2,), seed=3)["methods"]["m"]
    assert a["qini"]["value"] == pytest.approx(b["qini"]["value"])
    assert a["curve"]["value"] == pytest.approx(b["curve"]["value"])


def test_ties_are_broken_at_random_but_repeatably():
    same = np.zeros(500)
    first = metrics.rank(same, seed=1)
    assert np.array_equal(first, metrics.rank(same, seed=1))
    assert not np.array_equal(first, metrics.rank(same, seed=2))
    assert not np.array_equal(first, np.arange(500))  # file order must not decide
    assert np.array_equal(np.sort(first), np.arange(500))  # still every user exactly once


def test_scores_that_are_not_numbers_are_refused():
    with pytest.raises(ValueError, match="finite"):
        metrics.rank(np.array([1.0, np.nan, 2.0]))


def test_too_few_users_is_refused():
    with pytest.raises(ValueError, match="at least"):
        metrics.edges(metrics.K * 10 - 1)


def test_curve_shape_and_the_random_line(world):
    df, truth = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    got = metrics.evaluate({"m": truth.tau}, t, y, ks=(0.1, 0.2), seed=1)
    m = got["methods"]["m"]
    assert len(m["curve"]["value"]) == metrics.K + 1
    assert len(m["tenths"]["value"]) == 10
    assert set(m["uplift_at"]) == {"0.1", "0.2"}
    # At 100% every ranking has shown the ad to everyone, so every curve ends on the random line.
    assert m["curve"]["value"][0] == 0
    assert m["curve"]["value"][-1] == pytest.approx(got["random"]["value"][-1])
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert m["curve"]["value"][-1] == pytest.approx(ate * 1000)


def test_the_bootstrap_range_has_the_size_theory_predicts(world):
    """The 95% range of the ad's total effect should match the textbook formula for the difference
    between two rates."""
    df, _ = world
    df = df.iloc[:30_000]
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    got = metrics.evaluate(
        {"m": np.zeros(len(df)) + np.arange(len(df)) % 7}, t, y, ks=(0.2,), bootstrap=300, seed=4
    )
    total = got["methods"]["m"]["curve"]
    measured = (total["hi"][-1] - total["lo"][-1]) / (2 * 1.96)
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    theory = 1000 * np.sqrt(p1 * (1 - p1) / (t == 1).sum() + p0 * (1 - p0) / (t == 0).sum())
    assert measured == pytest.approx(theory, rel=0.25)


def test_a_shuffled_ad_flag_finds_nothing(world):
    """With the ad flag shuffled, the ad did nothing to anyone by construction. A fair measure must
    then score about zero, even for a ranking that is perfect on the real flags."""
    df, truth = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    got = metrics.evaluate({"truth": truth.tau}, t, y, ks=(0.2,), placebo=12, seed=2)["methods"][
        "truth"
    ]
    assert got["placebo"]["real"] > 0.3
    assert abs(got["placebo"]["shuffled_mean"]) < 0.05
    assert got["placebo"]["shuffled_largest"] < 0.2


def test_differences_use_the_same_redraws(world):
    """A better method's edge is measured on the same redraws, so its range is narrower than the
    two methods' own ranges would suggest."""
    df, truth = world
    df = df.iloc[:30_000]
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    n = len(df)
    scores = {
        "good": truth.tau[:n],
        "ok": truth.tau[:n] + np.random.default_rng(0).standard_normal(n) * 0.02,
    }
    got = metrics.evaluate(scores, t, y, ks=(0.2,), bootstrap=80, seed=6)
    diff = got["differences"]["ok_minus_good"]["qini"]
    own = got["methods"]["good"]["qini"]
    assert diff["hi"] - diff["lo"] < own["hi"] - own["lo"]


def test_mismatched_inputs_are_refused():
    with pytest.raises(ValueError, match="one entry per user"):
        metrics.evaluate({"m": np.zeros(2_000)}, np.zeros(1_999), np.zeros(2_000), ks=(0.2,))


def test_the_made_up_world_has_the_four_kinds_of_people():
    _, truth = synth.make(50_000, seed=2)
    assert (truth.tau > 0.05).mean() > 0.05  # persuadables exist
    assert (truth.tau < -0.01).mean() > 0.05  # sleeping dogs exist
    assert (abs(truth.tau) < 0.005).mean() > 0.05  # and plenty for whom the ad changes nothing


def test_weights_of_one_change_nothing(world):
    df, _ = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    score = {"s": np.random.default_rng(0).standard_normal(len(df))}
    kwargs = {"ks": (0.2,), "bootstrap": 5, "seed": 1}
    plain = metrics.evaluate(score, t, y, **kwargs)
    ones = metrics.evaluate(score, t, y, weights=np.ones(len(df)), **kwargs)
    assert plain["methods"]["s"]["qini"] == ones["methods"]["s"]["qini"]
    assert np.array_equal(plain["random"]["value"], ones["random"]["value"])


def test_a_user_with_weight_zero_is_left_out():
    """Whatever happened to a user who counts for nothing must not move any number."""
    rng = np.random.default_rng(3)
    n = 4_000
    t = (rng.random(n) < 0.5).astype(np.int8)
    y = (rng.random(n) < 0.1 + 0.05 * t).astype(np.int8)
    score = {"s": rng.standard_normal(n)}
    w = np.ones(n)
    w[: n // 2] = 0.0
    scrambled = y.copy()
    scrambled[: n // 2] = rng.integers(0, 2, n // 2)
    a = metrics.evaluate(score, t, y, ks=(0.2,), bootstrap=5, weights=w)
    b = metrics.evaluate(score, t, scrambled, ks=(0.2,), bootstrap=5, weights=w)
    assert a["methods"]["s"]["qini"] == b["methods"]["s"]["qini"]
    assert np.array_equal(a["random"]["value"], b["random"]["value"])


def test_counting_every_user_twice_changes_no_rate_or_score(world):
    df, _ = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    score = {"s": np.random.default_rng(0).standard_normal(len(df))}
    once = metrics.evaluate(score, t, y, ks=(0.2,))
    twice = metrics.evaluate(score, t, y, ks=(0.2,), weights=np.full(len(df), 2.0))
    assert twice["methods"]["s"]["qini"]["value"] == pytest.approx(
        once["methods"]["s"]["qini"]["value"], rel=1e-9
    )
    assert twice["random"]["value"] == pytest.approx(once["random"]["value"], rel=1e-9)


def test_bad_weights_are_refused(world):
    df, _ = world
    t, y = df["treatment"].to_numpy()[:2_000], df["visit"].to_numpy()[:2_000]
    score = {"s": np.arange(2_000.0)}
    for bad in (np.ones(5), -np.ones(2_000), np.full(2_000, np.nan)):
        with pytest.raises(ValueError, match="weights"):
            metrics.evaluate(score, t, y, ks=(0.2,), weights=bad)
    with pytest.raises(ValueError, match="shuffled-flag"):
        metrics.evaluate(score, t, y, ks=(0.2,), weights=np.ones(2_000), placebo=2)
