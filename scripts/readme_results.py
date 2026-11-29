"""Put the headline results of the latest FULL run into the README.

    python scripts/readme_results.py

Reads reports/summary.json and reports/summary.md and rewrites the part of README.md between the
RESULTS markers. It refuses to use a demo or a sample run: only the full run on the real data may
appear in the README, so nothing made up or partial can slip in.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


class ReadmeError(RuntimeError):
    pass


def block(summary: dict, headline: str) -> str:
    meta = summary["meta"]
    if meta.get("demo") or meta.get("sample"):
        raise ReadmeError(
            "These results are from a demo or a sample run. Only the full run goes in the README."
        )
    sha = (meta.get("data") or {}).get("sha256") or ""
    fingerprint = f", data file fingerprint `{sha[:12]}`" if sha else ""
    return (
        f"Full run on the real data, finished {meta['generated_at']}. "
        f"Settings `{meta['config_id']}`{fingerprint}. The page has the charts and every number: "
        "https://anny-chan.github.io/uplift-targeting/\n\n" + headline.strip() + "\n"
    )


def update(readme: str, summary: dict, headline: str) -> str:
    if (
        readme.count(START) != 1
        or readme.count(END) != 1
        or readme.index(START) > readme.index(END)
    ):
        raise ReadmeError(f"README.md must contain exactly one {START} ... {END} pair.")
    head, rest = readme.split(START)
    _, tail = rest.split(END)
    return f"{head}{START}\n{block(summary, headline)}{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]) if argv else Path(".")
    try:
        summary = json.loads((root / "reports" / "summary.json").read_text(encoding="utf-8"))
        headline = (root / "reports" / "summary.md").read_text(encoding="utf-8")
        readme = (root / "README.md").read_text(encoding="utf-8")
        (root / "README.md").write_text(update(readme, summary, headline), encoding="utf-8")
    except (OSError, ReadmeError, json.JSONDecodeError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("README.md updated with the latest full run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
