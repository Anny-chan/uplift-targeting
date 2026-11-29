"""Checks for the two exercises. They compare your functions with the project's own, and with a
made-up world where the right answer is known."""

from __future__ import annotations

import my_qini
import my_t_learner
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from uplift import metrics, synth


def not_written_yet(call):
    try:
        return call()
    except NotImplementedError:
        pytest.fail(
            "You have not written this function yet. Open the file and follow its instructions."
        )


def reference(score, t, y):
    order = np.argsort(-score)
    counts = metrics.Ranked(order, t, y).counts()
    return metrics.gain(counts), metrics.observe(counts, (0.2,)).qini


@pytest.fixture(scope="module")
def world():
    df, truth = synth.make(30_000, seed=3)
    return df, truth


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_qini_matches_the_projects_own_on_random_data(seed):
    rng = np.random.default_rng(seed)
    n = 5_000
    t = (rng.random(n) < 0.7).astype(int)
    score = rng.standard_normal(n)
    y = (rng.random(n) < 0.1 + 0.1 * t * (score > 0)).astype(int)
    gain, qini = not_written_yet(lambda: my_qini.gain_and_qini(score, t, y))
    want_gain, want_qini = reference(score, t, y)
    assert np.asarray(gain).shape == (101,), "gain must have 101 numbers (k = 0 to 100)"
    assert np.allclose(gain, want_gain), "your gain curve differs from the project's"
    assert qini == pytest.approx(want_qini), "your Qini score differs from the project's"


def test_qini_is_zero_at_the_start_and_the_total_at_the_end(world):
    df, truth = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    gain, _ = not_written_yet(lambda: my_qini.gain_and_qini(truth.tau, t, y))
    n = len(df)
    total = (y[t == 1].mean() - y[t == 0].mean()) * n
    assert gain[0] == 0
    assert gain[100] == pytest.approx(total)


def test_knowing_the_truth_scores_high_and_random_scores_about_zero(world):
    df, truth = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    _, best = not_written_yet(lambda: my_qini.gain_and_qini(truth.tau, t, y))
    _, random = my_qini.gain_and_qini(np.random.default_rng(1).standard_normal(len(df)), t, y)
    assert best > 0.3
    assert abs(random) < 0.2


def test_only_the_order_of_the_scores_matters(world):
    df, truth = world
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    _, a = not_written_yet(lambda: my_qini.gain_and_qini(truth.tau, t, y))
    _, b = my_qini.gain_and_qini(10 * truth.tau + 3, t, y)
    assert a == pytest.approx(b)


def _reference_t_learner(x_train, t, y, x_new):
    with_ad = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(
        x_train[t == 1], y[t == 1]
    )
    without = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(
        x_train[t == 0], y[t == 0]
    )
    return with_ad.predict_proba(x_new)[:, 1] - without.predict_proba(x_new)[:, 1]


def test_t_learner_matches_the_reference(world):
    df, _ = world
    features = [c for c in df.columns if c.startswith("f")]
    x = df[features].to_numpy(np.float32)
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    mine = not_written_yet(
        lambda: my_t_learner.t_learner_scores(x[:20_000], t[:20_000], y[:20_000], x[20_000:])
    )
    want = _reference_t_learner(x[:20_000], t[:20_000], y[:20_000], x[20_000:])
    assert np.asarray(mine).shape == (10_000,)
    assert np.allclose(mine, want), "your scores differ: check which users each model learns from"


def test_t_learner_finds_the_right_people(world):
    df, _ = world
    features = [c for c in df.columns if c.startswith("f")]
    x = df[features].to_numpy(np.float32)
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    scores = not_written_yet(
        lambda: my_t_learner.t_learner_scores(x[:20_000], t[:20_000], y[:20_000], x[20_000:])
    )
    got = metrics.evaluate({"mine": np.asarray(scores)}, t[20_000:], y[20_000:], ks=(0.2,))
    assert got["methods"]["mine"]["qini"]["value"] > 0.1
