"""The experiment, start to finish.

For each random cut of the users (one per seed in ``config.toml``) and each outcome:

1. every method learns from the **train** users only;
2. every method's ranking is measured on the **valid** users, and the method with the best Qini
   score there is named the winner. Test users have not been touched yet;
3. only then are the rankings measured on the **test** users, with 95% ranges and the shuffled-flag
   check. The test users never influence a choice of method or setting.

The first seed gives the main result. The other seeds only repeat steps 1 to 3 without the
extras, to show how much the answer depends on the luck of the cut.
"""

from __future__ import annotations

import math
import platform
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import sklearn

from . import learners, metrics
from .config import Config
from .data import TREATMENT, feature_columns, split_indices

METHOD_INFO = {
    "response": {
        "label": "Likely visitors",
        "plain": "Ranks people by how likely they are to visit or buy when they can see the ad. It "
        "cannot tell 'because of the ad' from 'would have come anyway'.",
    },
    "s_learner": {
        "label": "One model",
        "plain": "One model gets the ad flag as an extra input. A person's gain is its answer with "
        "the ad on minus its answer with the ad off.",
    },
    "t_learner": {
        "label": "Two models",
        "plain": "One model learns from people who could see the ad, another from people who "
        "could not. A person's gain is the first one's answer minus the second one's.",
    },
    "x_learner": {
        "label": "Cross models",
        "plain": "Starts like two models, then learns each person's estimated gain directly and "
        "blends the results. Made for tests where one group is much bigger than the other.",
    },
}
OUTCOME_INFO = {
    "visit": {
        "label": "Website visit",
        "noun": "visits",
        "actor": "visitors",
        "question": "Did the person visit the advertiser's website?",
    },
    "conversion": {
        "label": "Purchase",
        "noun": "purchases",
        "actor": "buyers",
        "question": "Did the person make a purchase (a conversion)? Much rarer, so noisier.",
    },
}


def method_label(method: str, outcome: str) -> str:
    """The name shown for a method ('Likely visitors' becomes 'Likely buyers' for purchases)."""
    if method == "response":
        return f"Likely {OUTCOME_INFO[outcome]['actor']}"
    return METHOD_INFO[method]["label"]


def average_effect(t: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """How much the ad changed the outcome rate, over everyone: a difference of two rates with a
    95% range from the usual formula for two proportions."""
    treated, control = t == 1, t == 0
    n_t, n_c = int(treated.sum()), int(control.sum())
    p_t, p_c = float(y[treated].mean()), float(y[control].mean())
    se = math.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    effect = p_t - p_c
    return {
        "n_treated": n_t,
        "n_control": n_c,
        "rate_treated": p_t,
        "rate_control": p_c,
        "effect": effect,
        "lo": effect - 1.96 * se,
        "hi": effect + 1.96 * se,
    }


def _best(valid_qini: dict[str, float]) -> str:
    """The method with the best Qini score on the valid users (a missing score counts as worst)."""
    return max(valid_qini, key=lambda m: -math.inf if math.isnan(valid_qini[m]) else valid_qini[m])


def run(
    df: pd.DataFrame,
    cfg: Config,
    *,
    meta: dict | None = None,
    models_for: Callable[[learners.Settings], learners.Models] = learners.Models,
    say: Callable[[str], None] = print,
) -> dict:
    """Run everything and return the summary (see ``report`` for how it is written out)."""
    started = time.perf_counter()
    features = feature_columns(df.columns)
    x = df[features].to_numpy(dtype=np.float32)
    t = df[TREATMENT].to_numpy(dtype=np.int8)
    ys = {o: df[o].to_numpy(dtype=np.int8) for o in cfg.outcomes}
    strata = t.astype(np.int64)
    for y in ys.values():
        strata = strata * 2 + y
    say(f"{len(df):,} users, {len(features)} features, outcomes: {', '.join(cfg.outcomes)}")

    per_seed: list[dict] = []
    main: dict[str, dict] = {}
    sizes: dict[str, int] = {}
    spent = {"fit_seconds": 0.0, "measure_seconds": 0.0}
    for i, seed in enumerate(cfg.seeds):
        is_main = i == 0
        parts = split_indices(strata, (cfg.train, cfg.valid, cfg.test), seed)
        train, valid, test = parts["train"], parts["valid"], parts["test"]
        if is_main:
            sizes = {name: int(len(idx)) for name, idx in parts.items()}
        say(f"seed {seed}: train {len(train):,}, valid {len(valid):,}, test {len(test):,}")
        this_seed: dict[str, dict] = {}
        for outcome in cfg.outcomes:
            y = ys[outcome]
            clock = time.perf_counter()
            fitted = learners.fit(
                cfg.methods,
                x[train],
                t[train],
                y[train],
                models_for(learners.Settings.from_config(cfg, seed)),
            )
            spent["fit_seconds"] += time.perf_counter() - clock
            say(
                f"  {outcome}: trained {len(cfg.methods)} methods "
                f"in {time.perf_counter() - clock:.0f}s"
            )

            clock = time.perf_counter()
            on_valid = metrics.evaluate(
                fitted.predict(x[valid]), t[valid], y[valid], ks=cfg.ks, seed=seed
            )
            valid_qini = {m: float(on_valid["methods"][m]["qini"]["value"]) for m in cfg.methods}
            winner = _best(valid_qini)  # chosen before any test user is scored

            on_test = metrics.evaluate(
                fitted.predict(x[test]),
                t[test],
                y[test],
                ks=cfg.ks,
                bootstrap=cfg.bootstrap if is_main else 0,
                placebo=cfg.placebo if is_main else 0,
                seed=seed,
            )
            spent["measure_seconds"] += time.perf_counter() - clock
            say(f"  {outcome}: winner on valid users: {winner}")
            this_seed[outcome] = {
                "winner": winner,
                "valid_qini": valid_qini,
                "test_qini": {
                    m: float(on_test["methods"][m]["qini"]["value"]) for m in cfg.methods
                },
            }
            if is_main:
                main[outcome] = {
                    "winner": winner,
                    "valid_qini": valid_qini,
                    "test": on_test,
                    "test_effect": average_effect(t[test], y[test]),
                }
        per_seed.append(this_seed)

    outcomes = {}
    for o in cfg.outcomes:
        m = main[o]
        outcomes[o] = {
            **OUTCOME_INFO[o],
            "labels": {meth: method_label(meth, o) for meth in cfg.methods},
            "effect": average_effect(t, ys[o]),
            "test_effect": m["test_effect"],
            "winner": m["winner"],
            "valid_qini": m["valid_qini"],
            "random": m["test"]["random"],
            "results": m["test"]["methods"],
            "differences": m["test"]["differences"],
            "robustness": {
                "seeds": list(cfg.seeds),
                "winners": [s[o]["winner"] for s in per_seed],
                "qini": {meth: [s[o]["test_qini"][meth] for s in per_seed] for meth in cfg.methods},
            },
        }
    return {
        "meta": {
            "project": "uplift-targeting",
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "users": len(df),
            "split": sizes,
            "config": asdict(cfg),
            "config_id": cfg.fingerprint(),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
            },
            "seconds": {
                "total": round(time.perf_counter() - started),
                "fit": round(spent["fit_seconds"]),
                "measure": round(spent["measure_seconds"]),
            },
            **(meta or {}),
        },
        "methods": {m: METHOD_INFO[m] for m in cfg.methods},
        "outcomes": outcomes,
    }
