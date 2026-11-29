"""Four ways of ranking users by how much the ad would change them.

Every method answers the same question for each user: "if this person is shown the ad, how much
more likely are they to visit than if they are not?" That difference is the *uplift*. We never see
it for one person (a person either sees the ad or does not), so each method estimates it from
the two groups the experiment created.

* ``response``  : the common shortcut. Ranks users by how likely they are to visit *after seeing the
  ad*. It cannot tell "visits because of the ad" from "would have visited anyway".
* ``t_learner`` : two models. One learns from users who saw the ad, one from users who did not. The
  uplift is what the first predicts minus what the second predicts.
* ``s_learner`` : one model that is given the ad flag as an extra input. The uplift is its
  prediction with the flag on minus with the flag off.
* ``x_learner`` : starts like the two models, then trains two more models on each user's *estimated*
  gain, and blends them. Made for experiments where one group is much bigger than the other (here
  85% / 15%).

The building block is a gradient boosted tree model (``HistGradientBoosting`` from scikit-learn),
the same for every method, with settings fixed in ``config.toml`` before any result was seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .config import METHODS, Config


@dataclass(frozen=True)
class Settings:
    max_iter: int = 200
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 500
    l2_regularization: float = 1.0
    n_iter_no_change: int = 10
    seed: int = 0

    @classmethod
    def from_config(cls, cfg: Config, seed: int) -> Settings:
        return cls(
            max_iter=cfg.max_iter,
            learning_rate=cfg.learning_rate,
            max_leaf_nodes=cfg.max_leaf_nodes,
            min_samples_leaf=cfg.min_samples_leaf,
            l2_regularization=cfg.l2_regularization,
            n_iter_no_change=cfg.n_iter_no_change,
            seed=seed,
        )


class Models:
    """Makes the building-block models. Tests swap in fakes to check the arithmetic exactly."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def _common(self) -> dict[str, object]:
        s = self.settings
        return {
            "max_iter": s.max_iter,
            "learning_rate": s.learning_rate,
            "max_leaf_nodes": s.max_leaf_nodes,
            "min_samples_leaf": s.min_samples_leaf,
            "l2_regularization": s.l2_regularization,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": s.n_iter_no_change,
            "random_state": s.seed,
        }

    def classifier(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(**self._common())

    def regressor(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(**self._common())


class _Constant:
    """Stands in for a model when a group never (or always) had the outcome: nothing to learn."""

    def __init__(self, value: float):
        self.value = value

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.full(len(x), 1 - self.value), np.full(len(x), self.value)])


def _fit_probability(models: Models, x: np.ndarray, y: np.ndarray):
    if len(y) == 0:
        raise ValueError("a group has no users, so the ad's effect cannot be estimated")
    if y.min() == y.max():
        return _Constant(float(y[0]))
    return models.classifier().fit(x, y)


def _probability(model, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def _with_flag(x: np.ndarray, flag: np.ndarray | float) -> np.ndarray:
    column = np.broadcast_to(np.asarray(flag, dtype=np.float32), (len(x),))
    return np.column_stack([x, column])


class Fitted:
    """The trained models behind the chosen methods, able to score any group of users."""

    def __init__(self, methods, treated_share, mu1, mu0, joint, tau1, tau0):
        self.methods = methods
        self.treated_share = treated_share
        self.mu1, self.mu0, self.joint, self.tau1, self.tau0 = mu1, mu0, joint, tau1, tau0

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """One score per user for every method. Higher means "show this person the ad first"."""
        scores: dict[str, np.ndarray] = {}
        if self.mu1 is not None:
            with_ad = _probability(self.mu1, x)  # chance of a visit if shown the ad
        if self.mu0 is not None:
            without_ad = _probability(self.mu0, x)  # chance of a visit if not shown
        for method in self.methods:
            if method == "response":
                scores[method] = with_ad
            elif method == "t_learner":
                scores[method] = with_ad - without_ad
            elif method == "s_learner":
                scores[method] = _probability(self.joint, _with_flag(x, 1.0)) - _probability(
                    self.joint, _with_flag(x, 0.0)
                )
            elif method == "x_learner":
                e = self.treated_share
                scores[method] = e * self.tau0.predict(x) + (1 - e) * self.tau1.predict(x)
        return scores


def fit(
    methods: tuple[str, ...] | list[str],
    x: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    models: Models,
) -> Fitted:
    """Train the models the chosen methods need, on training users only.

    ``x`` holds the features, ``t`` is 1 for users who could be shown the ad and 0 for control,
    ``y`` is 1 if the user visited (or bought). Models that several methods share are trained once.
    """
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; choose from {list(METHODS)}")
    treated = np.asarray(t) == 1
    wants = set(methods)

    mu1 = mu0 = joint = tau1 = tau0 = None
    if wants & {"response", "t_learner", "x_learner"}:
        mu1 = _fit_probability(models, x[treated], y[treated])
    if wants & {"t_learner", "x_learner"}:
        mu0 = _fit_probability(models, x[~treated], y[~treated])
    if "s_learner" in wants:
        joint = _fit_probability(models, _with_flag(x, np.asarray(t, dtype=np.float32)), y)
    if "x_learner" in wants:
        # Each treated user's gain, estimated: what they did minus what the control-group model
        # says they would have done. Each control user's gain: what the treated-group model says
        # they would have done, minus what they did. Then learn those gains directly.
        gain_if_treated = y[treated] - _probability(mu0, x[treated])
        gain_if_control = _probability(mu1, x[~treated]) - y[~treated]
        tau1 = models.regressor().fit(x[treated], gain_if_treated)
        tau0 = models.regressor().fit(x[~treated], gain_if_control)
    return Fitted(tuple(methods), float(treated.mean()), mu1, mu0, joint, tau1, tau0)
