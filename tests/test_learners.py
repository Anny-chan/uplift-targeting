"""Do the four methods do the arithmetic they claim, and do they learn from the right users?

Most tests use "fake" building-block models that just remember simple averages. With those, the
right answer can be worked out on paper, so any slip in how the methods combine them shows up as an
exact mismatch. A last test checks that the real models find the right people in the made-up world.
"""

from __future__ import annotations

import numpy as np
import pytest

from uplift import learners, metrics
from uplift.learners import Models, Settings


class FakeClassifier:
    """Predicts the average outcome it was trained on. If it was trained with an ad-flag column
    (a 4th column here), it keeps one average per flag value, like a model that uses the flag."""

    def __init__(self, log):
        self.log = log

    def fit(self, x, y):
        self.log.append(("classifier", x.copy(), y.copy()))
        self.uses_flag = x.shape[1] == 4
        if self.uses_flag:
            self.by_flag = {f: y[x[:, 3] == f].mean() for f in (0.0, 1.0)}
        self.mean = y.mean()
        return self

    def predict_proba(self, x):
        p = (
            np.array([self.by_flag[v] for v in x[:, 3]])
            if self.uses_flag
            else np.full(len(x), self.mean)
        )
        return np.column_stack([1 - p, p])


class FakeRegressor:
    def __init__(self, log):
        self.log = log

    def fit(self, x, y):
        self.log.append(("regressor", x.copy(), y.copy()))
        self.mean = y.mean()
        return self

    def predict(self, x):
        return np.full(len(x), self.mean)


class FakeModels(Models):
    def __init__(self):
        super().__init__(Settings())
        self.log = []

    def classifier(self):
        return FakeClassifier(self.log)

    def regressor(self):
        return FakeRegressor(self.log)


@pytest.fixture
def tiny():
    """100 users who could see the ad (half visit) and 100 who could not (a fifth visit):
    the ad adds exactly 0.3 to everyone's chance of a visit."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 3)).astype(np.float32)
    t = np.array([1] * 100 + [0] * 100)
    y = np.array([1] * 50 + [0] * 50 + [1] * 20 + [0] * 80)
    return x, t, y


def test_every_method_gives_the_answer_worked_out_on_paper(tiny):
    x, t, y = tiny
    fitted = learners.fit(learners.METHODS, x, t, y, FakeModels())
    got = fitted.predict(x)
    assert got["response"] == pytest.approx(0.5)  # what happens when they see the ad
    assert got["t_learner"] == pytest.approx(0.5 - 0.2)  # two models: seen minus not seen
    assert got["s_learner"] == pytest.approx(0.5 - 0.2)  # one model: flag on minus flag off
    assert got["x_learner"] == pytest.approx(0.3)  # both estimated gains are 0.3, so is the blend


def test_the_response_shortcut_learns_only_from_users_who_could_see_the_ad(tiny):
    x, t, y = tiny
    models = FakeModels()
    learners.fit(["response"], x, t, y, models)
    assert len(models.log) == 1
    _, seen_x, seen_y = models.log[0]
    assert len(seen_x) == 100 and seen_y.mean() == pytest.approx(0.5)


def test_shared_models_are_trained_once(tiny):
    x, t, y = tiny
    models = FakeModels()
    learners.fit(["response", "t_learner", "x_learner"], x, t, y, models)
    kinds = [k for k, _, _ in models.log]
    assert kinds.count("classifier") == 2  # one for each group, shared by the three methods
    assert kinds.count("regressor") == 2  # the cross method's two gain models


class SizeAwareRegressor(FakeRegressor):
    """Like the fake regressor, but it adds 0.001 for every training user, so the gain model learned
    from the treated users and the one learned from the control users give different answers."""

    def fit(self, x, y):
        super().fit(x, y)
        self.mean = y.mean() + len(y) / 1000
        return self


class SizeAwareModels(FakeModels):
    def regressor(self):
        return SizeAwareRegressor(self.log)


def test_the_cross_method_blends_the_two_gain_models_by_the_share_who_saw_the_ad():
    """The method's rule: score = e * (gain model learned on control users) + (1 - e) * (gain model
    learned on treated users), where e is the share who could see the ad. With 75% treated, the
    control-trained model gets the weight 0.75. A swapped rule gives a different number."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 3)).astype(np.float32)
    t = np.array([1] * 300 + [0] * 100)  # 75% could see the ad
    y = np.array([1] * 240 + [0] * 60 + [1] * 20 + [0] * 80)  # visit rates 0.8 and 0.2
    fitted = learners.fit(["x_learner"], x, t, y, SizeAwareModels())
    true_gain = 0.8 - 0.2
    tau1 = true_gain + 300 / 1000  # learned on the 300 treated users
    tau0 = true_gain + 100 / 1000  # learned on the 100 control users
    assert fitted.treated_share == pytest.approx(0.75)
    assert fitted.predict(x)["x_learner"] == pytest.approx(0.75 * tau0 + 0.25 * tau1)


def test_a_group_where_nobody_visits_does_not_crash():
    x = np.random.default_rng(2).standard_normal((300, 3)).astype(np.float32)
    t = np.array([1] * 150 + [0] * 150)
    y = np.array([1] * 30 + [0] * 120 + [0] * 150)  # nobody in the control group visits
    out = learners.fit(learners.METHODS, x, t, y, Models(Settings(max_iter=5))).predict(x)
    assert all(np.isfinite(v).all() for v in out.values())
    assert out["t_learner"].mean() > 0


def test_an_empty_group_is_refused():
    x = np.zeros((10, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="no users"):
        learners.fit(["t_learner"], x, np.ones(10), np.ones(10), FakeModels())


def test_unknown_methods_are_refused(tiny):
    x, t, y = tiny
    with pytest.raises(ValueError, match="unknown methods"):
        learners.fit(["magic"], x, t, y, FakeModels())


@pytest.fixture(scope="module")
def big_world():
    """Bigger than the shared world, because the gap between methods is only reliable with enough
    users: the same lesson as for the real data."""
    from uplift import synth

    df, _ = synth.make(200_000, seed=7)
    return df


def test_the_real_models_find_the_right_people_in_the_made_up_world(big_world):
    """The point of the whole project, in miniature. In a world where we know who the ad changes,
    the three uplift methods must find them far better than the 'who will visit' shortcut."""
    df = big_world
    features = [c for c in df.columns if c.startswith("f")]
    x = df[features].to_numpy(np.float32)
    t, y = df["treatment"].to_numpy(), df["visit"].to_numpy()
    cut = 120_000
    models = Models(Settings(max_iter=80, min_samples_leaf=100, seed=3))
    scores = learners.fit(learners.METHODS, x[:cut], t[:cut], y[:cut], models).predict(x[cut:])
    got = metrics.evaluate(scores, t[cut:], y[cut:], ks=(0.2,), seed=3)["methods"]
    q = {m: got[m]["qini"]["value"] for m in scores}
    for method in ("s_learner", "t_learner", "x_learner"):
        assert q[method] > 0.25, q
        assert q[method] > q["response"] + 0.1, q
