"""Shared set-up for the tests.

Everything here uses made-up users from ``uplift.synth``, where we know the true effect of the ad
for every person. That is what lets a test say "this method must find the right people".
"""

from __future__ import annotations

import pytest

from uplift import synth
from uplift.config import Config


@pytest.fixture(scope="session")
def world():
    """80,000 made-up users and the truth about them (built once and shared)."""
    df, truth = synth.make(80_000, seed=5)
    return df, truth


@pytest.fixture(scope="session")
def fast_cfg() -> Config:
    """Small, quick settings: enough to learn the made-up world, far too small for the real file."""
    return Config(
        sample_rows=0,
        seeds=(11, 12),
        max_iter=60,
        min_samples_leaf=50,
        bootstrap=20,
        placebo=4,
        ks=(0.1, 0.2, 0.3),
    )
