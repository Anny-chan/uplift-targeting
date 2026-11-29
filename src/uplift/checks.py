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
    worst_name, worst = "", 0.0
    for c in features:
        x = df[c].to_numpy()
        a, b = x[t].astype(np.float64), x[~t].astype(np.float64)
        if len(a) == 0 or len(b) == 0:
            break
        spread = np.sqrt((a.var() + b.var()) / 2)
        smd = abs(a.mean() - b.mean()) / spread if spread > 0 else 0.0
        if smd > worst:
            worst_name, worst = c, float(smd)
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
        detail = (
            f"largest difference between the two groups: {worst:.4f} "
            f"(on {worst_name or 'no feature'}). "
            f"Below {alike:.3g} counts as alike; {apart:.3g} or more means the groups were not "
            "chosen at random."
        )
        checks.append(Check("Ad group and control group look alike", status, detail))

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
