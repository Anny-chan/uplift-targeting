"""Health checks on the data, run before any model is trained.

The most important one is the randomization check. Everything this project says about "the ad
caused this" rests on the experiment having handed out the ad at random. If the people who got
the ad already differed from the others before it ran, a difference in visits could be about those
people and not about the ad. So we compare the two groups on every feature before doing anything
else.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .data import AFTER_THE_AD, OUTCOMES, TREATMENT, feature_columns

# What Criteo's page says about the corrected file (v2): about 85% treated, and these average rates.
EXPECTED_TREATED_SHARE = 0.85
EXPECTED_RATE = {"visit": 0.047, "conversion": 0.0029}

# A standardized difference is the gap between the group averages in units of the feature's spread.
# Below 0.02 the groups are, for practical purposes, the same; 0.1 is the usual line for
# "not alike".
BALANCE_OK = 0.02
BALANCE_FAIL = 0.10


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # "ok", "warn", "fail" or "info"
    detail: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def overall(checks: list[Check]) -> str:
    statuses = {c.status for c in checks}
    return "fail" if "fail" in statuses else "warn" if "warn" in statuses else "ok"


def group_gaps(df: pd.DataFrame, features: list[str], t: np.ndarray) -> list[tuple[str, float]]:
    """Each feature's standardized difference between ad group and control, biggest first."""
    if t.all() or not t.any():
        return []
    gaps = []
    for c in features:
        x = df[c].to_numpy()
        a, b = x[t].astype(np.float64), x[~t].astype(np.float64)
        spread = np.sqrt((a.var() + b.var()) / 2)
        gaps.append((c, float(abs(a.mean() - b.mean()) / spread) if spread > 0 else 0.0))
    return sorted(gaps, key=lambda g: -g[1])


def ad_share_by_value(df: pd.DataFrame, name: str, t: np.ndarray) -> Check:
    """In a fair experiment the share of users who could get the ad is the same for every value of
    every feature. Here it is shown for the most unequal feature: for each of its values when it
    has few, otherwise for each tenth of the users sorted by it."""
    title = f"Share who could get the ad, across {name}"
    x = df[name].to_numpy()
    values = np.unique(x)
    if len(values) <= 10:
        codes = np.searchsorted(values, x)
        labels = [f"{v:.4g}" for v in values]
    else:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
        codes = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        labels = [f"tenth {i + 1}" for i in range(len(edges) - 1)]
    users = np.bincount(codes, minlength=len(labels))
    shares = np.bincount(codes, weights=t.astype(np.float64), minlength=len(labels)) / np.maximum(
        users, 1
    )
    if len(values) <= 10:
        text = "for each value of the feature: " + ", ".join(
            f"{lab} {s:.3f}" for lab, s in zip(labels, shares, strict=True)
        )
    else:
        text = "for each tenth of the users, lowest to highest: " + ", ".join(
            f"{s:.3f}" for s in shares
        )
    return Check(title, "info", text)


def guess_the_group(
    df: pd.DataFrame, features: list[str], t: np.ndarray, *, max_rows: int = 500_000, seed: int = 0
) -> Check:
    """Can a model tell, from the features alone, who was allowed to get the ad?

    In a fair experiment it cannot: the score (AUC) is 0.5, as with a coin flip. Each user is
    scored by a model that never saw that user (two halves, each scoring the other).
    """
    title = "Can the features tell who could get the ad?"
    if t.sum() < 100 or (~t).sum() < 100:
        return Check(title, "info", "not enough users in one of the groups to try")
    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(len(df), size=min(len(df), max_rows), replace=False))
    x, y = df[features].to_numpy()[take], t[take]
    half = rng.random(len(take)) < 0.5
    chance = np.empty(len(take))
    for fit, score in ((half, ~half), (~half, half)):
        model = HistGradientBoostingClassifier(
            max_iter=60, learning_rate=0.1, early_stopping=False, random_state=seed
        )
        chance[score] = model.fit(x[fit], y[fit]).predict_proba(x[score])[:, 1]
    auc = float(roc_auc_score(y, chance))
    return Check(
        title,
        "info",
        f"score {auc:.3f} on {len(take):,} users. 0.5 means no better than a coin flip, which is "
        "what a fair experiment gives; the further above 0.5, the less the groups look random.",
    )


def run(df: pd.DataFrame, *, expected_rows: int | None = None, sample: bool = False) -> list[Check]:
    features = feature_columns(df.columns)
    needed = [TREATMENT, *OUTCOMES, *AFTER_THE_AD]
    missing = [c for c in needed if c not in df.columns]
    if missing or not features:
        return [Check("Columns", "fail", f"missing: {missing or 'the f0, f1, ... features'}")]
    checks = [
        Check(
            "Columns",
            "ok",
            f"{len(features)} features ({features[0]} to {features[-1]}), treatment, visit, "
            "conversion, exposure",
        )
    ]

    n = len(df)
    if sample:
        checks.append(
            Check("Number of users", "info", f"{n:,} (a random sample, not the full file)")
        )
    elif expected_rows and n != expected_rows:
        checks.append(
            Check("Number of users", "fail", f"{n:,}, but the published file has {expected_rows:,}")
        )
    else:
        checks.append(Check("Number of users", "ok", f"{n:,}"))

    bad = [c for c in features if not np.isfinite(df[c].to_numpy()).all()]
    checks.append(
        Check("No missing values", "fail", f"missing or infinite in {bad}")
        if bad
        else Check("No missing values", "ok", "every feature is a finite number for every user")
    )

    flags = df[[TREATMENT, *OUTCOMES, *AFTER_THE_AD]]
    not_binary = [c for c in flags.columns if not flags[c].isin([0, 1]).all()]
    if not_binary:
        checks.append(Check("Flags are 0 or 1", "fail", f"other values in {not_binary}"))
        return checks
    checks.append(Check("Flags are 0 or 1", "ok", "treatment, visit, conversion and exposure"))

    t = df[TREATMENT].to_numpy() == 1
    share = float(t.mean())
    gap = abs(share - EXPECTED_TREATED_SHARE)
    status = "ok" if gap <= 0.01 else "warn" if gap <= 0.03 else "fail"
    checks.append(
        Check(
            "Share who could get the ad",
            status,
            f"{share:.3f} (Criteo's page says about {EXPECTED_TREATED_SHARE})",
        )
    )

    for outcome, expected in EXPECTED_RATE.items():
        rate = float(df[outcome].mean())
        ok = abs(rate - expected) <= 0.25 * expected
        checks.append(
            Check(
                f"Average {outcome} rate",
                "ok" if ok else "warn",
                f"{rate:.4f} (Criteo's page says about {expected})",
            )
        )

    # Randomization check: how different are treated and control users before anything happened?
    gaps = group_gaps(df, features, t)
    worst_name, worst = gaps[0] if gaps else ("", 0.0)
    if t.all() or not t.any():
        checks.append(
            Check("Ad group and control group look alike", "fail", "one of the two groups is empty")
        )
    else:
        # With few users, chance alone makes two random groups differ a little. Anything
        # smaller than that noise is not a sign of trouble, so the lines move out in a small
        # sample. With the real 14 million users they stay at 0.02 and 0.1.
        noise = float(np.sqrt(1 / t.sum() + 1 / (~t).sum()))
        alike, apart = max(BALANCE_OK, 4 * noise), max(BALANCE_FAIL, 6 * noise)
        status = "ok" if worst < alike else "warn" if worst < apart else "fail"
        biggest = ", ".join(f"{name} {gap:.3f}" for name, gap in gaps[:3])
        detail = (
            f"largest differences between the two groups: {biggest}. "
            f"Below {alike:.3g} counts as alike; {apart:.3g} or more means the groups were not "
            "chosen at random."
        )
        checks.append(Check("Ad group and control group look alike", status, detail))
        # Two more lines that only describe, so a reader can judge how much a gap matters.
        checks.append(ad_share_by_value(df, worst_name, t))
        checks.append(guess_the_group(df, features, t))

    exposure = df[AFTER_THE_AD[0]].to_numpy() == 1
    leak = int((exposure & ~t).sum())
    checks.append(
        Check(
            "Exposure only where the ad was allowed",
            "ok" if leak == 0 else "warn",
            "no user in the control group is marked as exposed"
            if leak == 0
            else f"{leak:,} control users are marked as exposed",
        )
    )

    bought = df["conversion"].to_numpy() == 1
    without_visit = int((bought & (df["visit"].to_numpy() == 0)).sum())
    checks.append(
        Check(
            "Buyers who did not visit",
            "info",
            f"{without_visit:,} of {int(bought.sum()):,} buyers have visit = 0",
        )
    )
    return checks
