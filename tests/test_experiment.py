"""The whole experiment, end to end, on made-up users, and the promises that keep it honest.

The `leakage` tests are the ones to read first. They show that nothing from the test users, and
nothing that is only known after the ad ran, can reach a model or influence a choice.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

from uplift import experiment, learners, metrics, report
from uplift.config import Config
from uplift.data import split_indices


def quiet(_message: str) -> None:
    pass


def without_clock(summary: dict) -> dict:
    """The summary minus the parts that depend on when and how fast it ran."""
    clean = copy.deepcopy(summary)
    clean["meta"].pop("generated_at")
    clean["meta"].pop("seconds")
    return clean


@pytest.fixture(scope="module")
def users(world):
    df, _ = world
    return df.iloc[:60_000].reset_index(drop=True)


@pytest.fixture(scope="module")
def summary(users, fast_cfg):
    return experiment.run(users, fast_cfg, say=quiet)


def test_the_summary_has_everything_the_page_needs(summary, fast_cfg):
    assert set(summary) == {"meta", "methods", "outcomes"}
    assert set(summary["methods"]) == set(fast_cfg.methods)
    assert summary["meta"]["users"] == 60_000
    assert sum(summary["meta"]["split"].values()) == 60_000
    for outcome in fast_cfg.outcomes:
        o = summary["outcomes"][outcome]
        assert o["winner"] in fast_cfg.methods
        assert set(o["results"]) == set(fast_cfg.methods)
        assert set(o["labels"]) == set(fast_cfg.methods)
        assert len(o["random"]["value"]) == metrics.K + 1
        assert o["robustness"]["seeds"] == list(fast_cfg.seeds)
        for r in o["results"].values():
            assert len(r["tenths"]["value"]) == 10
            assert (r["placebo"] is not None) and r["qini"]["lo"] is not None


def test_the_summary_can_be_written_as_strict_json(summary):
    text = json.dumps(report.jsonable(summary), allow_nan=False)
    assert json.loads(text)["meta"]["config_id"] == summary["meta"]["config_id"]


def test_the_same_settings_give_the_same_numbers(users, fast_cfg, summary):
    again = experiment.run(users, fast_cfg, say=quiet)
    assert without_clock(report.jsonable(again)) == without_clock(report.jsonable(summary))


def test_the_winner_is_the_best_method_on_the_validation_users(summary):
    for o in summary["outcomes"].values():
        best = max(o["valid_qini"], key=o["valid_qini"].get)
        assert o["winner"] == best


def test_the_response_shortcut_is_named_after_what_is_counted(summary):
    assert summary["outcomes"]["visit"]["labels"]["response"] == "Likely visitors"
    assert summary["outcomes"]["conversion"]["labels"]["response"] == "Likely buyers"
    assert experiment.method_label("t_learner", "visit") == "Two models"


def test_the_ads_average_effect_by_hand():
    got = experiment.average_effect(np.array([1, 1, 1, 1, 0, 0]), np.array([1, 1, 0, 0, 0, 0]))
    assert got["n_treated"] == 4 and got["n_control"] == 2
    assert got["rate_treated"] == 0.5 and got["rate_control"] == 0.0
    assert got["effect"] == 0.5 and got["lo"] < 0.5 < got["hi"]


def test_a_missing_score_never_wins():
    assert experiment._best({"a": math.nan, "b": -0.2, "c": -0.5}) == "b"


# ---------------------------------------------------------------------------------------------
# Leakage: promises about what a model is allowed to see and what a choice is allowed to use.
# ---------------------------------------------------------------------------------------------


def _strata(df: pd.DataFrame, outcomes) -> np.ndarray:
    """How `experiment.run` labels users before the split (this test must stay in step with it)."""
    strata = df["treatment"].to_numpy().astype(np.int64)
    for o in outcomes:
        strata = strata * 2 + df[o].to_numpy().astype(np.int64)
    return strata


@pytest.mark.leakage
def test_models_learn_from_the_training_users_and_the_twelve_features_only(
    users, fast_cfg, monkeypatch
):
    seen = []
    real_fit = learners.fit

    def spy(methods, x, t, y, models):
        seen.append((x.copy(), t.copy(), y.copy()))
        return real_fit(methods, x, t, y, models)

    monkeypatch.setattr(experiment.learners, "fit", spy)
    cfg = fast_cfg.with_overrides(seeds=(11,), bootstrap=0, placebo=0)
    experiment.run(users, cfg, say=quiet)

    features = [f"f{i}" for i in range(12)]
    train = split_indices(_strata(users, cfg.outcomes), (cfg.train, cfg.valid, cfg.test), 11)[
        "train"
    ]
    assert len(seen) == len(cfg.outcomes)
    for (x, t, y), outcome in zip(seen, cfg.outcomes, strict=True):
        assert x.shape == (
            len(train),
            12,
        )  # exactly the f columns; no treatment, outcome or exposure
        assert np.array_equal(x, users[features].to_numpy(np.float32)[train])
        assert np.array_equal(t, users["treatment"].to_numpy()[train])
        assert np.array_equal(y, users[outcome].to_numpy()[train])


@pytest.mark.leakage
def test_the_answer_does_not_depend_on_the_exposure_column(users, fast_cfg):
    """'Exposure' (did the user really see the ad) is only known after the ad ran. Replace it with
    nonsense and every number must stay exactly the same."""
    scrambled = users.copy()
    scrambled["exposure"] = np.random.default_rng(0).integers(0, 2, len(users)).astype(np.int8)
    a = experiment.run(users, fast_cfg, say=quiet)
    b = experiment.run(scrambled, fast_cfg, say=quiet)
    assert without_clock(report.jsonable(a)) == without_clock(report.jsonable(b))


@pytest.mark.leakage
def test_the_winner_is_chosen_on_validation_users_before_any_test_user_is_scored(
    users, fast_cfg, monkeypatch
):
    calls = []
    real_evaluate = metrics.evaluate

    def spy(scores, t, y, **kwargs):
        got = real_evaluate(scores, t, y, **kwargs)
        calls.append({"n": len(t), "bootstrap": kwargs.get("bootstrap", 0), "got": got})
        return got

    monkeypatch.setattr(experiment.metrics, "evaluate", spy)
    cfg = fast_cfg.with_overrides(seeds=(11,))
    result = experiment.run(users, cfg, say=quiet)

    sizes = result["meta"]["split"]
    assert len(calls) == 2 * len(cfg.outcomes)
    for i, outcome in enumerate(cfg.outcomes):
        valid_call, test_call = calls[2 * i], calls[2 * i + 1]  # validation first, then test
        assert valid_call["n"] == sizes["valid"] and valid_call["bootstrap"] == 0
        assert test_call["n"] == sizes["test"]
        picked = max(cfg.methods, key=lambda m: valid_call["got"]["methods"][m]["qini"]["value"])
        assert result["outcomes"][outcome]["winner"] == picked


def _same_effect_for_everyone_world(n: int = 20_000) -> pd.DataFrame:
    """The ad adds exactly 5 points to everyone's chance of a visit, the same for every person, so
    no ranking can beat random. Besides five harmless features there is a 'row number' column,
    which a model could use to memorize individual users if it ever saw them."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.standard_normal((n, 5)).astype(np.float32), columns=[f"f{i}" for i in range(5)]
    )
    df["f5"] = np.arange(n, dtype=np.float32)
    df["treatment"] = (rng.random(n) < 0.5).astype(np.int8)
    df["visit"] = (rng.random(n) < 0.10 + 0.05 * df["treatment"]).astype(np.int8)
    return df


MEMORIZER = Config(
    outcomes=("visit",),
    methods=("t_learner",),
    seeds=(1,),
    max_iter=120,
    learning_rate=0.3,
    max_leaf_nodes=255,
    min_samples_leaf=1,
    n_iter_no_change=1000,  # never stop early: memorize everything the model is allowed to see
    bootstrap=0,
    placebo=0,
    ks=(0.2,),
)


@pytest.mark.leakage
def test_a_model_cannot_memorize_users_it_never_trained_on(monkeypatch):
    """With a row-number column and a model built to memorize, results on test users must still be
    no better than random when there is nothing to find. And the same test must raise the alarm if
    test users DO leak into training (checked on the next lines, so the test itself is trusted)."""
    df = _same_effect_for_everyone_world()
    clean = experiment.run(df, MEMORIZER, say=quiet)["outcomes"]["visit"]["results"]["t_learner"][
        "qini"
    ]["value"]
    assert abs(clean) < 0.2

    real_split = experiment.split_indices

    def leaky_split(strata, fractions, seed):
        parts = real_split(strata, fractions, seed)
        parts["train"] = np.arange(
            len(strata)
        )  # the mistake we guard against: test users in training
        return parts

    monkeypatch.setattr(experiment, "split_indices", leaky_split)
    leaked = experiment.run(df, MEMORIZER, say=quiet)["outcomes"]["visit"]["results"]["t_learner"][
        "qini"
    ]["value"]
    assert leaked > 0.5 and leaked > clean + 0.4
