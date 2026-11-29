"""The settings file is the pre-registration: it must be read exactly and refuse nonsense."""

from __future__ import annotations

from pathlib import Path

import pytest

from uplift import config
from uplift.config import Config, ConfigError

REPO = Path(__file__).resolve().parent.parent


def test_the_committed_settings_file_matches_the_defaults_in_the_code():
    """If someone edits config.toml (or the defaults) alone, this fails, so the two cannot drift."""
    assert config.load(REPO / "config.toml") == Config()


def test_the_fingerprint_is_stable_and_changes_with_any_setting():
    a = Config()
    assert a.fingerprint() == Config().fingerprint()
    assert len(a.fingerprint()) == 12
    assert a.fingerprint() != a.with_overrides(max_iter=201).fingerprint()
    assert a.fingerprint() != a.with_overrides(seeds=(1, 2)).fingerprint()


def test_overrides_ignore_none_and_are_checked():
    a = Config()
    assert a.with_overrides(sample_rows=None, bootstrap=None) == a
    assert a.with_overrides(sample_rows=1000).sample_rows == 1000
    with pytest.raises(ConfigError):
        a.with_overrides(bootstrap=-1)


@pytest.mark.parametrize(
    "change",
    [
        {"train": 0.5},  # no longer adds up to 1
        {"seeds": ()},
        {"seeds": (1, 1)},
        {"outcomes": ("revenue",)},
        {"methods": ("magic",)},
        {"ks": (0.255,)},  # not a whole percent
        {"ks": (1.0,)},
    ],
)
def test_nonsense_settings_are_refused(change):
    with pytest.raises(ConfigError):
        Config(**change).validate()


def test_a_typo_in_the_settings_file_is_an_error_not_a_silent_default(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[models]\nmax_itter = 100\n")
    with pytest.raises(ConfigError, match="unknown setting"):
        config.load(path)


def test_missing_and_broken_files_have_clear_messages(tmp_path):
    with pytest.raises(ConfigError, match="Cannot find"):
        config.load(tmp_path / "none.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("this is = = not toml")
    with pytest.raises(ConfigError, match="not valid TOML"):
        config.load(bad)
