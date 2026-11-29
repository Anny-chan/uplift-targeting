"""The 'deliberate mistakes' script must keep matching the code it breaks, or the claim in the
README ("the tests caught all of them") would quietly go stale."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "mutation_check", ROOT / "scripts" / "mutation_check.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_deliberate_mistake_still_applies_to_the_code():
    module = _load()
    assert len(module.MUTATIONS) >= 10
    for what, relative, old, new, tests in module.MUTATIONS:
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert source.count(old) == 1, f"no longer matches exactly once: {what}"
        assert old != new
        assert (ROOT / tests).exists()
