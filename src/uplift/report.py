"""Writing the results to disk, in a form people and programs can both read.

``summary.json``  every number the web page shows, and the settings that produced it
``summary.md``    the same headline numbers as tables, for the README
``health.json``   the data checks that ran before anything else
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np


def jsonable(obj):
    """Turn numpy numbers and arrays into plain Python, and NaN into null (JSON has no NaN).
    Numbers keep 7 significant digits, which is far more than the data can support."""
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if not math.isfinite(value) else float(f"{value:.7g}")
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    return obj


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write(summary: dict, out_dir: Path | str) -> list[Path]:
    out = Path(out_dir)
    clean = jsonable(summary)
    files = [
        out / "summary.json",
        out / "summary.md",
        out / "health.json",
    ]
    atomic_write(files[0], json.dumps(clean, indent=1) + "\n")
    atomic_write(files[1], markdown(clean))
    health = clean.get("meta", {}).get("health", {"status": "unknown", "checks": []})
    atomic_write(files[2], json.dumps(health, indent=1) + "\n")
    return files


def _per_1000(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 1000:.1f}"


def _number(value: float | None, fmt: str) -> str:
    """A number, or 'n/a' where the data could not give one (it is null in the JSON)."""
    return "n/a" if value is None else format(value, fmt)


def _stat(stat: dict | None, fmt: str, scale: float = 1.0) -> str:
    """'value (lo to hi)' for one number with a 95% range."""
    if not stat or stat.get("value") is None:
        return "n/a"
    text = format(stat["value"] * scale, fmt)
    if stat.get("lo") is None or stat.get("hi") is None:
        return text
    return f"{text} ({format(stat['lo'] * scale, fmt)} to {format(stat['hi'] * scale, fmt)})"


def markdown(summary: dict) -> str:
    """The headline tables. Reads the cleaned summary (plain numbers, no numpy)."""
    meta = summary["meta"]
    cfg = meta["config"]
    lines = [
        f"Run on {meta['users']:,} users. Test group: {meta['split']['test']:,} users the "
        f"models never saw. Settings {meta['config_id']}. Ranges are 95% bootstrap ranges.",
        "",
    ]
    ks = [f"{k:g}" for k in cfg["ks"]]
    show = [k for k in ("0.1", "0.2", "0.3") if k in ks] or ks[:3]
    for o in summary["outcomes"].values():
        e = o["effect"]
        lines += [
            f"### {o['label']}",
            "",
            f"Showing the ad changed the {o['noun']} rate from {e['rate_control'] * 100:.3f}% "
            f"(control, {e['n_control']:,} users) to {e['rate_treated'] * 100:.3f}% "
            f"(could see the ad, {e['n_treated']:,} users): "
            f"**{e['effect'] * 1000:+.2f} {o['noun']} per 1,000 users** "
            f"(95% range {e['lo'] * 1000:+.2f} to {e['hi'] * 1000:+.2f}).",
            "",
            f"Winner on the validation users: **{o['labels'][o['winner']]}**.",
            "",
        ]
        versus = o.get("differences", {}).get(f"{o['winner']}_minus_response")
        if versus and o["winner"] != "response":
            lines += [
                f"Winner minus the shortcut ({o['labels']['response']}), "
                f"Qini score on the test users: {_stat(versus['qini'], '+.3f')}.",
                "",
            ]
        w = o.get("weighted")
        if w:
            eff, gap = w["effect_per_1000"], w.get("winner_minus_response")
            lines += [
                "Re-check with weights that even out small gaps between the ad group and the "
                f"control group (test users): average effect {_stat(eff['weighted'], '+.2f')} "
                f"{o['noun']} per 1,000 users, against {_number(eff['plain']['value'], '+.2f')} "
                "without weights"
                + (f"; winner minus the shortcut, Qini score {_stat(gap, '+.3f')}" if gap else "")
                + f"; methods in the same order: {'yes' if w['same_order'] else 'no'}"
                + f"; conclusions hold: {'yes' if w['holds'] else 'no'}.",
                "",
            ]
        lines += [
            "| Method | Qini score | Share of all extra "
            f"{o['noun']} found in the top {show[1] if len(show) > 1 else show[0]} |"
            + "".join(
                f" Extra {o['noun']} per 1,000 shown the ad, top {float(k) * 100:g}% |"
                for k in show
            ),
            "|---|---|---|" + "---|" * len(show),
        ]
        mid = show[1] if len(show) > 1 else show[0]
        lines.append(
            f"| Random order | 0 | {float(mid) * 100:.0f}% |"
            + "".join(f" {_per_1000(e['effect'])} |" for _ in show)
        )
        for m, r in o["results"].items():
            label = o["labels"][m] + (" (winner)" if m == o["winner"] else "")
            lines.append(
                f"| {label} | {_stat(r['qini'], '.3f')} "
                f"| {_stat(r['capture_at'][mid], '.0f', 100)}% |"
                + "".join(f" {_stat(r['uplift_at'][k], '.1f')} |" for k in show)
            )
        lines.append("")
        checks = [
            f"{o['labels'][m]}: shuffled {_number(r['placebo']['shuffled_mean'], '+.3f')} "
            f"(largest {_number(r['placebo']['shuffled_largest'], '.3f')}) "
            f"vs real {_number(r['placebo']['real'], '.3f')}"
            for m, r in o["results"].items()
            if r.get("placebo")
        ]
        if checks:
            lines += [
                "Shuffled-flag check (Qini score with the ad flags shuffled; should be near 0):",
                "",
            ]
            lines += [f"- {c}" for c in checks] + [""]
        rob = o["robustness"]
        if len(rob["seeds"]) > 1:
            lines += [
                f"Repeated with {len(rob['seeds'])} different random cuts (seeds "
                f"{', '.join(map(str, rob['seeds']))}); winners: "
                f"{', '.join(o['labels'][w] for w in rob['winners'])}.",
                "",
            ]
    return "\n".join(lines)
