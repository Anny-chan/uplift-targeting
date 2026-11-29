"""The settings that shape the experiment.

They live in ``config.toml`` and are written down, and committed, before the first run on the real
data. ``Config.fingerprint`` is a short code for the exact settings, stored with every report so a
result can always be traced back to the settings that made it.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

METHODS = ("response", "s_learner", "t_learner", "x_learner")
OUTCOMES = ("visit", "conversion")
DEFAULT_PATH = Path("config.toml")


class ConfigError(ValueError):
    """The settings file is missing, has a typo, or does not make sense."""


@dataclass(frozen=True)
class Config:
    # data
    data_file: str = "data/criteo-uplift-v2.1.csv.gz"
    expected_rows: int = 13_979_592
    sample_rows: int = 0
    # split
    train: float = 0.6
    valid: float = 0.2
    test: float = 0.2
    seeds: tuple[int, ...] = (2026, 2027, 2028)
    # models
    outcomes: tuple[str, ...] = OUTCOMES
    methods: tuple[str, ...] = METHODS
    max_iter: int = 200
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 500
    l2_regularization: float = 1.0
    n_iter_no_change: int = 10
    # evaluation
    ks: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50)
    bootstrap: int = 500
    placebo: int = 20

    def validate(self) -> None:
        if (
            min(self.train, self.valid, self.test) <= 0
            or abs(self.train + self.valid + self.test - 1.0) > 1e-9
        ):
            raise ConfigError("train, valid and test must be positive and add up to 1")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ConfigError("seeds must be a non-empty list of different whole numbers")
        if not self.outcomes or any(o not in OUTCOMES for o in self.outcomes):
            raise ConfigError(f"outcomes must be chosen from {list(OUTCOMES)}")
        if not self.methods or any(m not in METHODS for m in self.methods):
            raise ConfigError(f"methods must be chosen from {list(METHODS)}")
        if any(abs(k * 100 - round(k * 100)) > 1e-9 or not 0 < k < 1 for k in self.ks):
            raise ConfigError("ks must be shares between 0 and 1 in whole percents, like 0.2")
        if self.bootstrap < 0 or self.placebo < 0 or self.sample_rows < 0:
            raise ConfigError("bootstrap, placebo and sample_rows cannot be negative")

    def with_overrides(self, **changes: object) -> Config:
        """A copy with some settings changed. ``None`` means "leave this one alone"."""
        cfg = replace(self, **{k: v for k, v in changes.items() if v is not None})
        cfg.validate()
        return cfg

    def fingerprint(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load(path: Path | str = DEFAULT_PATH) -> Config:
    path = Path(path)
    if not path.exists():
        raise ConfigError(
            f"Cannot find the settings file {path}. Run this from the project folder."
        )
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from e
    known = {f.name: f for f in fields(Config)}
    values: dict[str, object] = {}
    for section, table in raw.items():
        if not isinstance(table, dict):
            raise ConfigError(f"{path}: '{section}' should be a [section]")
        for key, value in table.items():
            name = "data_file" if (section, key) == ("data", "file") else key
            if name not in known:
                raise ConfigError(f"{path}: unknown setting '{section}.{key}'")
            values[name] = tuple(value) if isinstance(value, list) else value
    cfg = Config(**values)
    cfg.validate()
    return cfg
