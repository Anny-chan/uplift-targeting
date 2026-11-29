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

from uplift import experiment, learners, metrics, report, weighting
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
    assert len(calls) == 3 * len(cfg.outcomes)
    for i, outcome in enumerate(cfg.outcomes):
        # validation first, then the test users, then the same test users again with weights
        valid_call, test_call, weighted_call = calls[3 * i : 3 * i + 3]
        assert valid_call["n"] == sizes["valid"] and valid_call["bootstrap"] == 0
        assert test_call["n"] == weighted_call["n"] == sizes["test"]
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


@pytest.mark.leakage
def test_the_weights_are_learned_from_training_users_and_never_see_an_outcome(
    users, fast_cfg, monkeypatch
):
    seen = []
    real = weighting.propensity_weights

    def spy(x_fit, t_fit, x, t, *, seed=0):
        seen.append((x_fit.copy(), t_fit.copy(), x.copy(), t.copy()))
        return real(x_fit, t_fit, x, t, seed=seed)

    monkeypatch.setattr(experiment.weighting, "propensity_weights", spy)
    cfg = fast_cfg.with_overrides(seeds=(11, 12), bootstrap=0, placebo=0)
    experiment.run(users, cfg, say=quiet)

    assert len(seen) == 1  # once, for the main seed, and shared by both outcomes
    parts = split_indices(_strata(users, cfg.outcomes), (cfg.train, cfg.valid, cfg.test), 11)
    features = users[[f"f{i}" for i in range(12)]].to_numpy(np.float32)
    x_fit, t_fit, x, t = seen[0]
    assert np.array_equal(x_fit, features[parts["train"]])
    assert np.array_equal(t_fit, users["treatment"].to_numpy()[parts["train"]])
    assert np.array_equal(x, features[parts["test"]])
    assert np.array_equal(t, users["treatment"].to_numpy()[parts["test"]])


def test_the_weighted_recheck_is_in_the_summary(summary, fast_cfg):
    for outcome in fast_cfg.outcomes:
        w = summary["outcomes"][outcome]["weighted"]
        assert set(w["qini"]) == set(fast_cfg.methods)
        assert isinstance(w["same_order"], bool) and isinstance(w["holds"], bool)
        # in a fair experiment the weights are about 1, so the average effect hardly moves
        plain = w["effect_per_1000"]["plain"]["value"]
        assert w["effect_per_1000"]["weighted"]["value"] == pytest.approx(plain, rel=0.25, abs=1.0)
        assert w["effect_per_1000"]["weighted"]["lo"] is not None  # it has its own 95% range
        spread = w["weights"]
        assert 0 < spread["min"] <= spread["p01"] <= 1.0 <= spread["p99"] <= spread["max"]
    json.dumps(report.jsonable(summary), allow_nan=False)


def _fake(qini, gap=None, lo=None, hi=None, effect=20.0):
    """Just the parts of metrics.evaluate's answer that `recheck` reads."""
    methods = {m: {"qini": {"value": q, "lo": None, "hi": None}} for m, q in qini.items()}
    differences = {}
    if gap is not None:
        differences["s_learner_minus_response"] = {"qini": {"value": gap, "lo": lo, "hi": hi}}
    line = {"value": np.linspace(0, effect, 101), "lo": None, "hi": None}
    return {"methods": methods, "differences": differences, "random": line}


METHODS3 = ["response", "s_learner", "t_learner"]


def test_the_recheck_holds_when_the_order_and_the_lead_survive():
    plain = _fake({"response": 0.1, "s_learner": 0.3, "t_learner": 0.2}, 0.2, 0.1, 0.3)
    weighted = _fake({"response": 0.12, "s_learner": 0.28, "t_learner": 0.18}, 0.16)
    got = experiment.recheck(plain, weighted, METHODS3, "s_learner")
    assert got["same_order"] and got["inside_plain_range"] is True and got["holds"] is True
    assert got["winner_minus_response"]["value"] == 0.16
    assert got["effect_per_1000"]["plain"]["value"] == pytest.approx(20.0)


def test_the_recheck_fails_when_the_order_changes():
    plain = _fake({"response": 0.1, "s_learner": 0.3, "t_learner": 0.2}, 0.2, 0.1, 0.3)
    weighted = _fake({"response": 0.1, "s_learner": 0.2, "t_learner": 0.3}, 0.1)
    got = experiment.recheck(plain, weighted, METHODS3, "s_learner")
    assert got["same_order"] is False and got["holds"] is False


def test_the_recheck_fails_when_the_lead_leaves_its_range():
    plain = _fake({"response": 0.1, "s_learner": 0.3, "t_learner": 0.2}, 0.2, 0.1, 0.3)
    weighted = _fake({"response": 0.05, "s_learner": 0.45, "t_learner": 0.2}, 0.4)
    got = experiment.recheck(plain, weighted, METHODS3, "s_learner")
    assert got["same_order"] is True and got["inside_plain_range"] is False
    assert got["holds"] is False


def test_the_recheck_when_the_shortcut_won_only_looks_at_the_order():
    plain = _fake({"response": 0.3, "s_learner": 0.2, "t_learner": 0.1})
    same = _fake({"response": 0.35, "s_learner": 0.2, "t_learner": 0.05})
    swapped = _fake({"response": 0.1, "s_learner": 0.2, "t_learner": 0.3})
    assert experiment.recheck(plain, same, METHODS3, "response")["holds"] is True
    got = experiment.recheck(plain, swapped, METHODS3, "response")
    assert got["inside_plain_range"] is None and got["holds"] is False
