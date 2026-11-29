"""Break the code on purpose, one small way at a time, and check that the tests notice.

A test suite that never fails proves nothing. This script makes a copy of the project, applies one
deliberate mistake at a time (a wrong sign, swapped weights, test users in the training part, ...)
and runs the tests that should catch it. Every mistake must make a test fail.

    python scripts/mutation_check.py

Your own files are never touched: the mistakes are made in a temporary copy.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (what goes wrong, file, text to replace, what to put there instead, tests that must notice)
MUTATIONS = [
    (
        "the gain ignores the size of the control group",
        "src/uplift/metrics.py",
        "return (rate_t - rate_c) * (n_t + n_c)",
        "return (rate_t - rate_c) * n_t",
        "tests/test_metrics.py",
    ),
    (
        "the Qini score measures the area under the curve, not above the random line",
        "src/uplift/metrics.py",
        "area = float(_trapezoid(g - GRID * total, GRID))",
        "area = float(_trapezoid(g, GRID))",
        "tests/test_metrics.py",
    ),
    (
        "ties are broken by file order instead of at random",
        "src/uplift/metrics.py",
        "shuffled = np.random.default_rng(seed).permutation(len(score))",
        "shuffled = np.arange(len(score))",
        "tests/test_metrics.py",
    ),
    (
        "the two-model score has the wrong sign",
        "src/uplift/learners.py",
        "scores[method] = with_ad - without_ad",
        "scores[method] = without_ad - with_ad",
        "tests/test_learners.py",
    ),
    (
        "the one-model score swaps the ad flag on and off",
        "src/uplift/learners.py",
        "scores[method] = _probability(self.joint, _with_flag(x, 1.0)) - _probability(",
        "scores[method] = _probability(self.joint, _with_flag(x, 0.0)) - _probability(",
        "tests/test_learners.py",
    ),
    (
        "the cross-model blend weights are swapped",
        "src/uplift/learners.py",
        "scores[method] = e * self.tau0.predict(x) + (1 - e) * self.tau1.predict(x)",
        "scores[method] = e * self.tau1.predict(x) + (1 - e) * self.tau0.predict(x)",
        "tests/test_learners.py",
    ),
    (
        "the 'likely visitors' shortcut learns from everybody, not only from users who saw the ad",
        "src/uplift/learners.py",
        "mu1 = _fit_probability(models, x[treated], y[treated])",
        "mu1 = _fit_probability(models, x, y)",
        "tests/test_learners.py",
    ),
    (
        "the split puts every user in the training part",
        "src/uplift/data.py",
        'parts["train"].append(group[:a])',
        'parts["train"].append(group)',
        "tests/test_data.py",
    ),
    (
        "the randomization check always says everything is fine",
        "src/uplift/checks.py",
        'status = "ok" if worst < alike else "warn" if worst < apart else "fail"',
        'status = "ok"',
        "tests/test_checks.py",
    ),
    (
        "the 'exposure' column (known only after the ad) is used as a feature",
        "src/uplift/experiment.py",
        "x = df[features].to_numpy(dtype=np.float32)",
        'x = df[[*features, "exposure"]].to_numpy(dtype=np.float32)',
        "tests/test_experiment.py",
    ),
    (
        "the winner is the worst method on the validation users",
        "src/uplift/experiment.py",
        "winner = _best(valid_qini)",
        "winner = min(valid_qini, key=valid_qini.get)",
        "tests/test_experiment.py",
    ),
    (
        "the models are trained on test users too",
        "src/uplift/experiment.py",
        "x[train],\n                t[train],\n                y[train],",
        "x[np.concatenate([train, test])],\n                t[np.concatenate([train, test])],\n"
        "                y[np.concatenate([train, test])],",
        "tests/test_experiment.py",
    ),
    (
        "the weight of a control user uses the ad-group chance instead of the control chance",
        "src/uplift/weighting.py",
        "(1.0 - share) / (1.0 - chance)",
        "(1.0 - share) / chance",
        "tests/test_weighting.py",
    ),
    (
        "the weights are learned from the test users themselves",
        "src/uplift/experiment.py",
        "x[train], t[train], x[test], t[test], seed=seed",
        "x[test], t[test], x[test], t[test], seed=seed",
        "tests/test_experiment.py",
    ),
    (
        "the re-check says the conclusions hold whatever the weights show",
        "src/uplift/experiment.py",
        '"holds": same_order and inside is not False,',
        '"holds": True,',
        "tests/test_experiment.py",
    ),
    (
        "a 'no answer' is written into the JSON as NaN, which is not valid JSON",
        "src/uplift/report.py",
        'return None if not math.isfinite(value) else float(f"{value:.7g}")',
        "return value",
        "tests/test_report.py",
    ),
]


def main() -> int:
    caught = 0
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "project"
        copy.mkdir()
        for name in ("src", "tests", "pyproject.toml", "config.toml"):
            source = ROOT / name
            if source.is_dir():
                shutil.copytree(source, copy / name, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy(source, copy / name)
        for what, relative, old, new, tests in MUTATIONS:
            path = copy / relative
            original = path.read_text(encoding="utf-8")
            if original.count(old) != 1:
                print(f"CANNOT APPLY  {what}  (the code it breaks has changed; update this script)")
                continue
            path.write_text(original.replace(old, new), encoding="utf-8")
            try:
                done = subprocess.run(
                    [sys.executable, "-m", "pytest", tests, "-x", "-q"],
                    cwd=copy,
                    capture_output=True,
                    text=True,
                )
            finally:
                path.write_text(original, encoding="utf-8")
            noticed = done.returncode != 0
            caught += noticed
            print(("caught   " if noticed else "ESCAPED  ") + what)
    print(f"\n{caught} of {len(MUTATIONS)} deliberate mistakes were caught by the tests.")
    return 0 if caught == len(MUTATIONS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
