"""Measuring how well a ranking finds the people an ad changes.

The picture to keep in mind: sort the users from "the ad should change this person most" to "least",
then walk down the list. After the top x% of users, ask: *if everyone up to here had been shown the
ad, instead of nobody, how many extra visits would that have produced?*

The experiment makes that answerable. It gave the ad to a random group and kept another random group
aside, so within the top x% we can compare the visit rate of the group that could see the ad with
the visit rate of the group that could not, and multiply the difference by the number of users
there. Drawn for x from 0% to 100%, that is the **gain curve**. A ranking that knows nothing follows
the straight line from (0%, 0) to (100%, everything the ad achieves). A ranking that finds the right
people bends above that line.

Two numbers summarize the bend:

* **capture** at x%: the share of all the extra visits the ad creates that are inside the top x%.
  Random targeting captures x%. (Target 20%, get 20%.) A good ranking might capture 40%.
* the **Qini score**: the area between the curve and the straight line, as a share of the extra
  visits the ad creates in total. 0 means no better than random. Higher is better.

Uncertainty comes from the bootstrap: redraw the users many times (each user is counted 0, 1,
2, ... times at random, like the original draw of users could have gone), recompute everything,
and take the range that holds 95% of the answers. Every method is measured on the *same* redraws,
so a difference between two methods is measured fairly.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

K = 100  # the ranking is cut into 100 slices of 1% of the users
GRID = np.linspace(0.0, 1.0, K + 1)  # 0%, 1%, ..., 100%
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed it


def rank(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Positions of the users from the highest score to the lowest.

    Users with exactly equal scores are put in random order (not in file order, which could hide
    a pattern or fake one).
    """
    score = np.asarray(score, dtype=np.float64)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("scores must be one finite number per user")
    shuffled = np.random.default_rng(seed).permutation(len(score))
    return shuffled[np.argsort(-score[shuffled], kind="stable")]


def edges(n: int) -> np.ndarray:
    """Where each 1% slice starts (and the end): K + 1 positions from 0 to n."""
    if n < 10 * K:
        raise ValueError(f"need at least {10 * K} users to measure a ranking, got {n}")
    return np.round(np.linspace(0, n, K + 1)).astype(np.int64)


@dataclass(frozen=True)
class Counts:
    """What is needed from each 1% slice: how many users could / could not see the ad, and how many
    of each had the outcome."""

    n_t: np.ndarray
    n_c: np.ndarray
    y_t: np.ndarray
    y_c: np.ndarray


def gain(c: Counts) -> np.ndarray:
    """Extra outcomes among the top x% of users, for x = 0%, 1%, ..., 100% (101 values)."""
    n_t = np.concatenate(([0.0], np.cumsum(c.n_t)))
    n_c = np.concatenate(([0.0], np.cumsum(c.n_c)))
    y_t = np.concatenate(([0.0], np.cumsum(c.y_t)))
    y_c = np.concatenate(([0.0], np.cumsum(c.y_c)))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t = np.where(n_t > 0, y_t / n_t, 0.0)
        rate_c = np.where(n_c > 0, y_c / n_c, 0.0)
    return (rate_t - rate_c) * (n_t + n_c)


@dataclass(frozen=True)
class Observed:
    gain: np.ndarray  # as above
    per_1000: np.ndarray  # the same, per 1,000 users in the whole group (not just the top x%)
    total: float  # extra outcomes if everyone had been shown the ad
    qini: float
    uplift_at: np.ndarray  # one value per k: extra outcomes per 1,000 users who are shown the ad
    capture_at: np.ndarray  # one value per k: share of all extra outcomes found in the top k
    tenths: np.ndarray  # the ad's measured effect per 1,000 users, in each tenth of the ranking


def observe(
    c: Counts, ks: tuple[float, ...] | list[float], ref_total: float | None = None
) -> Observed:
    """Everything we report, for one ranking, from its slice counts.

    ``ref_total`` is only for the shuffled-flag check, where the Qini score is divided by the total
    of the *real* experiment so the two scores are in the same units.
    """
    g = gain(c)
    n = float(c.n_t.sum() + c.n_c.sum())
    total = float(g[-1])
    reference = total if ref_total is None else ref_total
    area = float(_trapezoid(g - GRID * total, GRID))
    qini = area / reference if reference > 0 else float("nan")
    capture = g / total if total > 0 else np.full_like(g, np.nan)
    at = [int(round(k * K)) for k in ks]

    tenths = np.full(10, np.nan)
    step = K // 10
    for j in range(10):
        part = slice(j * step, (j + 1) * step)
        n_t, n_c = c.n_t[part].sum(), c.n_c[part].sum()
        if n_t > 0 and n_c > 0:
            tenths[j] = (c.y_t[part].sum() / n_t - c.y_c[part].sum() / n_c) * 1000
    return Observed(
        gain=g,
        per_1000=g / n * 1000,
        total=total,
        qini=qini,
        uplift_at=np.array([g[i] / (GRID[i] * n) * 1000 for i in at]),
        capture_at=np.array([capture[i] for i in at]),
        tenths=tenths,
    )


class Ranked:
    """Users in the order a method would show them the ad, ready to be counted slice by slice."""

    def __init__(self, order: np.ndarray, t: np.ndarray, y: np.ndarray):
        self.order = order
        self.t = np.asarray(t, dtype=np.float64)[order]
        self.y = np.asarray(y, dtype=np.float64)[order]
        self.starts = edges(len(order))[:-1]

    def counts(
        self, weights: np.ndarray | None = None, treatment: np.ndarray | None = None
    ) -> Counts:
        """Per-slice counts. ``weights`` (already in ranked order) count each user that many times:
        all ones is the real data, random whole numbers is one bootstrap redraw. ``treatment``
        replaces the real ad flags (for the shuffled-flag check)."""
        t = self.t if treatment is None else treatment
        treated = t if weights is None else weights * t
        control = (1.0 - t) if weights is None else weights - treated
        y = self.y

        def per_slice(values: np.ndarray) -> np.ndarray:
            return np.add.reduceat(values, self.starts)

        return Counts(
            per_slice(treated), per_slice(control), per_slice(treated * y), per_slice(control * y)
        )


def _range(reps: list) -> tuple[np.ndarray, np.ndarray]:
    """The 2.5th and 97.5th percentile across redraws: the 95% range."""
    stack = np.asarray(reps, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a slice that is NaN in every redraw
        lo, hi = np.nanpercentile(stack, [2.5, 97.5], axis=0)
    return lo, hi


def _stat(value, reps: list) -> dict:
    if not reps:
        return {"value": value, "lo": None, "hi": None}
    lo, hi = _range(reps)
    return {"value": value, "lo": lo, "hi": hi}


def evaluate(
    scores: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    *,
    ks: tuple[float, ...] | list[float],
    bootstrap: int = 0,
    placebo: int = 0,
    seed: int = 0,
    weights: np.ndarray | None = None,
) -> dict:
    """Measure every method's ranking on one group of users.

    ``scores`` maps a method name to one score per user. ``t`` is the ad flag, ``y`` the outcome.
    With ``bootstrap`` > 0 every number gets a 95% range. With ``placebo`` > 0 the ad flag is also
    shuffled that many times: a fair measure must find nothing then.

    ``weights`` (one per user) makes some users count more than others, for example to even out a
    small gap between the ad group and the control group (see ``weighting``). Weights that are
    all 1 change nothing. They are tied to the real ad flags, so they cannot be combined with the
    shuffled-flag check.
    """
    t = np.asarray(t)
    n = len(t)
    if any(len(s) != n for s in scores.values()) or len(y) != n:
        raise ValueError("scores, ad flags and outcomes must all have one entry per user")
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (n,) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("weights must be one finite, non-negative number per user")
        if placebo:
            raise ValueError("the shuffled-flag check needs the real, unweighted users")
    ranked = {m: Ranked(rank(s, seed), t, y) for m, s in scores.items()}
    observed = {
        m: observe(r.counts(None if weights is None else weights[r.order]), ks)
        for m, r in ranked.items()
    }

    redraws: dict[str, list[Observed]] = {m: [] for m in ranked}
    for b in range(bootstrap):
        draw = np.random.default_rng([seed, 17, b]).poisson(1.0, n).astype(np.float64)
        if weights is not None:
            draw = draw * weights
        for m, r in ranked.items():
            redraws[m].append(observe(r.counts(draw[r.order]), ks))

    shuffled: dict[str, list[float]] = {m: [] for m in ranked}
    for s in range(placebo):
        fake = np.random.default_rng([seed, 99, s]).permutation(t).astype(np.float64)
        for m, r in ranked.items():
            shuffled[m].append(
                observe(r.counts(treatment=fake[r.order]), ks, observed[m].total).qini
            )

    methods: dict[str, dict] = {}
    for m, o in observed.items():
        reps = redraws[m]
        methods[m] = {
            "qini": _stat(o.qini, [r.qini for r in reps]),
            "uplift_at": {
                f"{k:g}": _stat(o.uplift_at[i], [r.uplift_at[i] for r in reps])
                for i, k in enumerate(ks)
            },
            "capture_at": {
                f"{k:g}": _stat(o.capture_at[i], [r.capture_at[i] for r in reps])
                for i, k in enumerate(ks)
            },
            "curve": _stat(o.per_1000, [r.per_1000 for r in reps]),
            "tenths": _stat(o.tenths, [r.tenths for r in reps]),
            "placebo": None
            if not placebo
            else {
                "real": o.qini,
                "shuffled_mean": float(np.mean(shuffled[m])),
                "shuffled_sd": float(np.std(shuffled[m])),
                "shuffled_largest": float(np.max(np.abs(shuffled[m]))),
            },
        }

    first = next(iter(observed))
    random_line = _stat(
        GRID * observed[first].per_1000[-1], [GRID * r.per_1000[-1] for r in redraws[first]]
    )

    names = list(scores)
    differences: dict[str, dict] = {}
    for i, a in enumerate(names):
        for b in names[:i]:
            differences[f"{a}_minus_{b}"] = {
                "qini": _stat(
                    observed[a].qini - observed[b].qini,
                    [ra.qini - rb.qini for ra, rb in zip(redraws[a], redraws[b], strict=True)],
                ),
                "uplift_at": {
                    f"{k:g}": _stat(
                        observed[a].uplift_at[j] - observed[b].uplift_at[j],
                        [
                            ra.uplift_at[j] - rb.uplift_at[j]
                            for ra, rb in zip(redraws[a], redraws[b], strict=True)
                        ],
                    )
                    for j, k in enumerate(ks)
                },
            }
    return {"users": n, "methods": methods, "random": random_line, "differences": differences}
