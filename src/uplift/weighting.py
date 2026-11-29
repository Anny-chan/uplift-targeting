"""Weights that even out small gaps between the group that could get the ad and the control group.

In a perfect experiment every user has the same chance of landing in the ad group (here 85%), so
comparing the two groups is fair. In the real file the split is not perfect: a few features differ
a little between the two groups (see the data checks). The plain comparison then mixes the ad's
effect with a small difference in who is in each group.

The fix is to count each user by how surprising their group was. A model guesses, from the 12
features only, each user's chance of being in the ad group. A user who was in the ad group although
the guess said "unlikely" stands for more people like them than usual, so they count more. In the
control group the same is done with the chance of *not* being in the ad group. If the split was
perfect, every guess is the overall share and every weight is exactly 1, so nothing changes.

Only features and the ad flag are used here, never an outcome. The model learns from the train
users and weights the test users, so test users never influence their own weight.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

# Fixed settings, not tuned: the model only has to notice whether the features say anything about
# who got the ad. The guess is kept away from 0 and 1 so a weight can never explode.
MAX_ITER = 60
LEARNING_RATE = 0.1
CLIP = (0.01, 0.99)


def guesser(seed: int) -> HistGradientBoostingClassifier:
    """The model that guesses a user's chance of being in the ad group from the features."""
    return HistGradientBoostingClassifier(
        max_iter=MAX_ITER, learning_rate=LEARNING_RATE, early_stopping=False, random_state=seed
    )


def propensity_weights(
    x_fit: np.ndarray, t_fit: np.ndarray, x: np.ndarray, t: np.ndarray, *, seed: int = 0
) -> np.ndarray:
    """One weight per user in ``x`` (``t`` says who was in the ad group).

    The guesser learns from ``x_fit`` / ``t_fit`` and is applied to ``x``. A user in the ad group
    gets ``share / chance``; a user in the control group gets ``(1 - share) / (1 - chance)``, where
    ``share`` is the overall ad-group share among the users it learned from. A perfect experiment
    gets weights close to 1 (the guesses then only wobble a little around ``share``).
    """
    share = float(np.mean(t_fit))
    chance = guesser(seed).fit(x_fit, t_fit).predict_proba(x)[:, 1]
    chance = np.clip(chance, *CLIP)
    return np.where(np.asarray(t) == 1, share / chance, (1.0 - share) / (1.0 - chance))
