"""Made-up experiments where we know the true answer.

Real data never tells you how much an ad *really* changed one person; this generator does, because
we wrote the rules. That is what lets the tests ask "does the method find the right people?" and
get a definite yes or no. It also powers ``python -m uplift demo``, which needs no download.

The made-up world has the four kinds of people every marketer worries about:

* *sure things*: visit anyway (high ``f0``), so the ad adds little;
* *persuadables*: visit only if they see the ad (high ``f2``, low ``f0``): the people to target;
* *sleeping dogs*: visit less after seeing the ad (``f4`` above 1);
* everyone else: no change.

It also has the trap in the real data: ``exposure`` (did the user really see the ad) is only known
after the ad runs and is linked to who was persuaded. A model that is allowed to use it looks
brilliant and is useless, so the tests check that ours never touches it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Truth:
    """What the generator knows and a real experiment never does."""

    p0: np.ndarray  # chance of a visit if the user is NOT shown the ad
    tau: np.ndarray  # extra chance of a visit caused by the ad (negative = the ad puts them off)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make(
    n: int = 200_000,
    *,
    seed: int = 0,
    strength: float = 1.0,
    treated_share: float = 0.85,
    imbalance: float = 0.0,
    n_features: int = 12,
) -> tuple[pd.DataFrame, Truth]:
    """Make ``n`` users shaped like the Criteo file: ``f0``.., ``treatment``, ``conversion``,
    ``visit``, ``exposure``.

    ``strength`` scales how much the ad changes people (0 = it changes nobody). ``imbalance`` > 0
    breaks the experiment on purpose: who gets the ad then depends on ``f0``, which is exactly what
    the randomization check must catch.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, n_features)).astype(np.float32)
    f = x.astype(np.float64)

    p0 = _sigmoid(-3.0 + 1.1 * f[:, 0] + 0.4 * f[:, 1])
    tau = strength * (0.10 * _sigmoid(3 * f[:, 2]) * (1 - _sigmoid(3 * f[:, 0])))
    tau = tau - strength * 0.03 * (f[:, 4] > 1.0)
    p1 = np.clip(p0 + tau, 0.001, 0.99)
    tau = p1 - p0  # after clipping, so the truth is exactly what was used

    logit_share = np.log(treated_share / (1 - treated_share))
    treatment = (rng.random(n) < _sigmoid(logit_share + imbalance * f[:, 0])).astype(np.int8)

    visit = (rng.random(n) < np.where(treatment == 1, p1, p0)).astype(np.int8)
    conversion = visit * (rng.random(n) < 0.05 + 0.04 * _sigmoid(f[:, 5]))
    exposure = treatment * (rng.random(n) < 0.02 + 0.6 * (tau > 0.04))

    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(n_features)])
    df["treatment"] = treatment
    df["conversion"] = conversion.astype(np.int8)
    df["visit"] = visit
    df["exposure"] = exposure.astype(np.int8)
    return df, Truth(p0=p0, tau=tau)
