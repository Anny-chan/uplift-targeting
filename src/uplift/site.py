"""The public web page: one self-contained HTML file with the results inside.

``build`` reads ``reports/summary.json`` and fills it into the page template in ``uplift/assets``.
The page needs no server and makes no requests to other sites, so it also works when it is opened
straight from a file (double-click ``index.html``).

Output in the chosen folder::

    index.html     the page, with its data inlined
    summary.json   the same numbers, for anyone who wants them
    .nojekyll      tells GitHub Pages to serve the files as they are
"""

from __future__ import annotations

import json
import os
import re
import shutil
from importlib import resources
from pathlib import Path

from .report import atomic_write

DEFAULT_REPO = "Anny-chan/uplift-targeting"
MARKER = re.compile(r"/\*(STYLE|SCRIPT|DATA)\*/")  # where page.html takes its parts


class SiteError(RuntimeError):
    """The page cannot be built."""


def repo_url(env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return f"https://github.com/{env.get('GITHUB_REPOSITORY') or DEFAULT_REPO}"


def _asset(name: str) -> str:
    return resources.files("uplift").joinpath("assets", name).read_text(encoding="utf-8")


def _inline_json(payload: object) -> str:
    """JSON that is safe to put inside a <script> tag: no '<' can end the tag or start a comment."""
    return json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")


def build(reports_dir: Path | str, out_dir: Path | str) -> Path:
    reports, out = Path(reports_dir), Path(out_dir)
    source = reports / "summary.json"
    if not source.exists():
        raise SiteError(
            f"There are no results in {reports}/ yet. Run `python -m uplift run` for the real "
            "experiment, or `python -m uplift demo` to see the page with made-up data."
        )
    try:
        summary = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SiteError(f"{source} is not valid JSON: {e}") from e

    parts = {
        "STYLE": _asset("page.css"),
        "SCRIPT": _asset("page.js"),
        "DATA": _inline_json({"summary": summary, "site": {"repo": repo_url()}}),
    }
    html = MARKER.sub(lambda m: parts[m.group(1)], _asset("page.html"))
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / "index.html", html)
    shutil.copyfile(source, out / "summary.json")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return out / "index.html"
