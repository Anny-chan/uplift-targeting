"""Weights that even out small gaps between the ad group and the control group.

The made-up worlds know the true effect of the ad, so these tests can ask the question that
matters: when the split was not fair, do the weights get the true effect back?
"""

from __future__ import annotations

import numpy as np

from uplift import metrics, synth, weighting
from uplift.data import feature_columns


def _arrays(df):
    x = df[feature_columns(df.columns)].to_numpy(np.float32)
    return x, df["treatment"].to_numpy(), df["visit"].to_numpy()


def _average_effect_per_1000(t, y, weights=None):
    """The ad's average effect per 1,000 users, as the scoring computes it."""
    score = {"any": np.random.default_rng(0).standard_normal(len(t))}
    got = metrics.evaluate(score, t, y, ks=(0.2,), weights=weights)
    return float(got["random"]["value"][-1])


def test_a_fair_experiment_gets_weights_close_to_one(world):
    df, _ = world
    x, t, _ = _arrays(df)
    w = weighting.propensity_weights(x[:50_000], t[:50_000], x[50_000:], t[50_000:], seed=0)
    # a model fitted on 50,000 users wobbles a little around the true share, so weights do too
    assert abs(w.mean() - 1) < 0.02 and w.std() < 0.15
    assert w.min() > 0.25 and w.max() < 4


def test_weights_get_the_true_effect_back_when_the_split_was_not_fair():
    """The ad went more often to people with a high f0, and those people also visit more anyway.
    The plain comparison credits the ad with those extra visits; the weights undo the unequal
    chances and land on the effect the ad really had."""
    df, truth = synth.make(400_000, seed=11, imbalance=0.3)
    x, t, y = _arrays(df)
    fit, test = np.arange(0, 200_000), np.arange(200_000, len(df))
    w = weighting.propensity_weights(x[fit], t[fit], x[test], t[test], seed=0)

    real = float(truth.tau[test].mean() * 1000)
    plain = _average_effect_per_1000(t[test], y[test])
    weighted = _average_effect_per_1000(t[test], y[test], w)
    print(f"real {real:.2f}, plain {plain:.2f}, weighted {weighted:.2f}")
    assert abs(plain - real) > 0.5 * real  # the unfair split badly overstates the effect
    # the weights put it right, up to the luck of which 200,000 users were drawn
    assert abs(weighted - real) < 0.25 * real
    assert abs(weighted - real) < abs(plain - real) / 3


def test_the_weights_keep_both_groups_at_their_overall_sizes():
    df, _ = synth.make(120_000, seed=4, imbalance=0.3)
    x, t, _ = _arrays(df)
    w = weighting.propensity_weights(x[:70_000], t[:70_000], x[70_000:], t[70_000:], seed=0)
    tt = t[70_000:] == 1
    share_after = w[tt].sum() / w.sum()
    assert abs(share_after - t[:70_000].mean()) < 0.01


def test_a_weight_can_never_explode():
    """If the features gave the ad group away completely, a weight would be 1/0. They are kept
    away from it."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((20_000, 3)).astype(np.float32)
    t = (x[:, 0] > 0).astype(np.int8)  # the first feature decides who gets the ad
    w = weighting.propensity_weights(x[:10_000], t[:10_000], x[10_000:], t[10_000:], seed=0)
    low, high = weighting.CLIP
    share = t[:10_000].mean()
    assert np.isfinite(w).all() and w.max() <= max(share / low, (1 - share) / low) + 1e-9
    assert w.min() >= min(share / high, (1 - share) / high) - 1e-9
