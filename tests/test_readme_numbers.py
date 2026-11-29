"""The numbers written by hand in the README's short version must be the ones that were measured.

The long block under it is rewritten by every full run. The short version is prose, so this test
keeps it honest: when reports/summary.json changes, it fails until the text says the new numbers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "reports" / "summary.json"
README = ROOT / "README.md"

pytestmark = pytest.mark.skipif(not SUMMARY.exists(), reason="there are no saved results yet")


def short_version(readme: str) -> str:
    found = re.search(r"<!-- SHORT:START -->(.*?)<!-- SHORT:END -->", readme, re.S)
    assert found, "README.md needs a <!-- SHORT:START --> ... <!-- SHORT:END --> block"
    return found.group(1)


def quoted_numbers(summary: dict) -> dict[str, str]:
    """Every number the short version quotes, written the way the README writes it."""
    visit, buy = summary["outcomes"]["visit"], summary["outcomes"]["conversion"]
    ev, eb = visit["effect"], buy["effect"]
    gain = visit["differences"]["s_learner_minus_response"]["qini"]
    top5 = {m: visit["results"][m]["uplift_at"]["0.05"]["value"] for m in ("s_learner", "response")}
    buyers = (ev["n_treated"] * eb["rate_treated"] + ev["n_control"] * eb["rate_control"]) / (
        ev["n_treated"] + ev["n_control"]
    )
    return {
        "visit rate, ad group": f"{ev['rate_treated'] * 100:.3f}%",
        "visit rate, control": f"{ev['rate_control'] * 100:.3f}%",
        "visits: effect per 1,000": f"{ev['effect'] * 1000:.2f}",
        "visits: effect, low end": f"{ev['lo'] * 1000:.2f}",
        "visits: effect, high end": f"{ev['hi'] * 1000:.2f}",
        "purchases: effect per 1,000": f"{eb['effect'] * 1000:.2f}",
        "purchases: effect, low end": f"{eb['lo'] * 1000:.2f}",
        "purchases: effect, high end": f"{eb['hi'] * 1000:.2f}",
        "visits: Qini of the winner": f"{visit['results']['s_learner']['qini']['value']:.3f}",
        "visits: Qini of the shortcut": f"{visit['results']['response']['qini']['value']:.3f}",
        "visits: lead of the winner": f"{gain['value']:+.3f}",
        "visits: lead, low end": f"{gain['lo']:+.3f}",
        "visits: lead, high end": f"{gain['hi']:+.3f}",
        "visits, top 5%: winner": f"{top5['s_learner']:.1f}",
        "visits, top 5%: shortcut": f"{top5['response']:.1f}",
        "purchases: Qini of the shortcut": f"{buy['results']['response']['qini']['value']:.3f}",
        "purchases: Qini of one model": f"{buy['results']['s_learner']['qini']['value']:.3f}",
        "purchases: Qini of two models": f"{buy['results']['t_learner']['qini']['value']:.3f}",
        "purchases: Qini of cross models": f"{buy['results']['x_learner']['qini']['value']:.3f}",
        "share of users who bought": f"{buyers * 100:.2f}%",
        "visits: effect with weights": (
            f"{visit['weighted']['effect_per_1000']['weighted']['value']:+.2f}"
        ),
    }


def load() -> dict:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if summary["meta"].get("demo") or summary["meta"].get("sample"):
        pytest.skip("the saved results are from a demo or a sample, not the full run")
    return summary


def test_the_short_version_says_the_numbers_that_were_measured():
    short = short_version(README.read_text(encoding="utf-8"))
    missing = {what: text for what, text in quoted_numbers(load()).items() if text not in short}
    assert not missing, f"the README's short version does not say these (as written): {missing}"


def test_a_changed_result_would_be_noticed():
    short = short_version(README.read_text(encoding="utf-8"))
    summary = load()
    summary["outcomes"]["visit"]["effect"]["effect"] = 0.02  # pretend the ad did twice as much
    quoted = quoted_numbers(summary)
    assert quoted["visits: effect per 1,000"] == "20.00"
    assert quoted["visits: effect per 1,000"] not in short
