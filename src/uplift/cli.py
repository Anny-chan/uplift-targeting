"""The command line: ``python -m uplift <command>``.

download   get the Criteo file (about 300 MB) into data/
check      read it and run the data checks only
run        the whole experiment; writes reports/ (or reports-sample/ for a partial run)
site       build the web page from the reports, into site/
demo       the same pipeline on made-up data, with no download: a quick way to see everything work
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import checks, config, data, experiment, report, site, synth
from .config import Config, ConfigError
from .data import DataError

LICENCE = "CC BY-NC-SA 4.0"
CREDIT = (
    "Criteo AI Lab, Criteo Uplift Modeling Dataset (v2.1). Diemert, Betlei, Renaudin, Amini: "
    "A Large Scale Benchmark for Uplift Modeling, AdKDD and TargetAd Workshop, KDD 2018."
)


def _print_checks(results: list[checks.Check]) -> None:
    marks = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL", "info": "info"}
    for c in results:
        print(f"  [{marks[c.status]}] {c.name}: {c.detail}")


def _health(results: list[checks.Check]) -> dict:
    return {"status": checks.overall(results), "checks": [c.to_dict() for c in results]}


def _config(args: argparse.Namespace) -> Config:
    cfg = config.load(args.config)
    seeds = cfg.seeds[: args.seeds] if getattr(args, "seeds", None) else None
    return cfg.with_overrides(
        sample_rows=getattr(args, "sample", None),
        bootstrap=getattr(args, "bootstrap", None),
        seeds=seeds,
    )


def cmd_download(args: argparse.Namespace) -> int:
    cfg = config.load(args.config)
    path = Path(cfg.data_file)
    if args.force:
        path.unlink(missing_ok=True)
    data.download(path)
    return 0


def _load_and_check(cfg: Config) -> tuple:
    start = time.perf_counter()
    df = data.load(
        cfg.data_file,
        sample_rows=cfg.sample_rows,
        expected_rows=cfg.expected_rows,
        seed=cfg.seeds[0],
    )
    print(f"Read {len(df):,} users in {time.perf_counter() - start:.0f}s")
    results = checks.run(df, expected_rows=cfg.expected_rows, sample=bool(cfg.sample_rows))
    _print_checks(results)
    return df, results


def cmd_check(args: argparse.Namespace) -> int:
    cfg = _config(args)
    _, results = _load_and_check(cfg)
    out = Path(args.out or ("reports-sample" if cfg.sample_rows else "reports"))
    report.atomic_write(
        out / "health.json", json.dumps(report.jsonable(_health(results)), indent=1) + "\n"
    )
    return 1 if checks.overall(results) == "fail" else 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _config(args)
    out = Path(args.out or ("reports-sample" if cfg.sample_rows else "reports"))
    df, results = _load_and_check(cfg)
    health = _health(results)
    if health["status"] == "fail":
        report.atomic_write(
            out / "health.json", json.dumps(report.jsonable(health), indent=1) + "\n"
        )
        print(
            "The data checks failed, so no model was trained. See the FAIL lines above.",
            file=sys.stderr,
        )
        return 1
    path = Path(cfg.data_file)
    summary = experiment.run(
        df,
        cfg,
        meta={
            "demo": False,
            "sample": bool(cfg.sample_rows),
            "commit": os.environ.get("GITHUB_SHA"),
            "health": health,
            "data": {
                "name": path.name,
                "sha256": data.sha256_of(path),
                "source": data.SOURCE_PAGE,
                "licence": LICENCE,
                "credit": CREDIT,
            },
        },
    )
    written = report.write(summary, out)
    print("Wrote " + ", ".join(str(p) for p in written))
    return 0


def cmd_site(args: argparse.Namespace) -> int:
    index = site.build(Path(args.reports), Path(args.out))
    print(f"Built {index}. Open it in a browser; it needs no internet.")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    base = Path(args.out)
    cfg = Config(
        sample_rows=0,
        seeds=(2026, 2027),
        max_iter=80,
        min_samples_leaf=100,
        bootstrap=100,
        placebo=10,
    )
    print(f"Making {args.rows:,} made-up users (no download needed)")
    df, _ = synth.make(args.rows, seed=1)
    results = checks.run(df, sample=True)
    _print_checks(results)
    summary = experiment.run(
        df,
        cfg,
        meta={
            "demo": True,
            "sample": False,
            "commit": None,
            "health": _health(results),
            "data": {
                "name": "made-up data",
                "sha256": None,
                "source": None,
                "licence": None,
                "credit": "Made-up users from uplift.synth. Not the Criteo experiment.",
            },
        },
    )
    report.write(summary, base / "reports")
    index = site.build(base / "reports", base)
    print(f"Built {index}. Open it in a browser. It shows MADE-UP data, not the real experiment.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uplift", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=str(config.DEFAULT_PATH), help="settings file")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download the Criteo file")
    p.add_argument("--force", action="store_true", help="download again even if the file exists")
    p.set_defaults(func=cmd_download)

    for name, func, help_text in (
        ("check", cmd_check, "read the data and run the data checks"),
        ("run", cmd_run, "run the whole experiment"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--sample", type=int, help="use about this many random users (quick check)")
        p.add_argument("--out", help="where to write the reports")
        if name == "run":
            p.add_argument("--seeds", type=int, help="use only the first N seeds")
            p.add_argument("--bootstrap", type=int, help="number of bootstrap redraws")
        p.set_defaults(func=func)

    p = sub.add_parser("site", help="build the web page from the reports")
    p.add_argument("--reports", default="reports")
    p.add_argument("--out", default="site")
    p.set_defaults(func=cmd_site)

    p = sub.add_parser("demo", help="run everything on made-up data and build the page")
    p.add_argument("--rows", type=int, default=250_000)
    p.add_argument("--out", default="site-demo")
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, DataError, site.SiteError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
