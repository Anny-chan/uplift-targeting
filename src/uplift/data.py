"""Getting the Criteo uplift file, reading it compactly, and cutting it into parts.

The file is about 300 MB compressed and 14 million rows. It is never copied into this repository:
it is Criteo's, shared under CC BY-NC-SA 4.0, and the download is automatic.
"""

from __future__ import annotations

import hashlib
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd

# Where the file comes from. Criteo's page gives one address (go.criteo.net). On 29 Nov 2026 that
# name no longer resolved from a GitHub runner, so the first address is Criteo's own copy on
# Hugging Face: same file name, about 297 MB, same row count. The page's address stays as a
# fallback in case it comes back. Either way the row count and columns are checked after reading.
FILE_NAME = "criteo-research-uplift-v2.1.csv.gz"
COPY_PAGE = "https://huggingface.co/datasets/criteo/criteo-uplift"
URLS = (
    f"{COPY_PAGE}/resolve/main/{FILE_NAME}",
    f"https://go.criteo.net/{FILE_NAME}",
    f"http://go.criteo.net/{FILE_NAME}",
)
SOURCE_PAGE = "https://ailab.criteo.com/?p=859"
TREATMENT = "treatment"
OUTCOMES = ("visit", "conversion")
# Whether the user really saw the ad. It is only known after the ad has run and it depends on who
# was persuaded, so it must never be used to predict anything. Features are only the f0.. columns.
AFTER_THE_AD = ("exposure",)
FEATURE = re.compile(r"^f(\d+)$")
MEGABYTE = 1 << 20


class DataError(RuntimeError):
    """The data is missing, damaged, or not what the project expects."""


class DownloadError(DataError):
    """The file could not be downloaded."""


def feature_columns(columns: Iterable[object]) -> list[str]:
    """The user features: ``f0``, ``f1``, ... in numeric order. Nothing else is ever a feature."""
    found = [(int(m.group(1)), str(c)) for c in columns if (m := FEATURE.match(str(c)))]
    return [name for _, name in sorted(found)]


def download(
    dest: Path | str,
    urls: tuple[str, ...] = URLS,
    *,
    timeout: float = 60.0,
    say: Callable[[str], None] = print,
) -> Path:
    """Download the file to ``dest`` unless it is already there. Tries each address in turn."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        say(f"Already downloaded: {dest} ({dest.stat().st_size / MEGABYTE:.0f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    problems: list[str] = []
    for url in urls:
        say(f"Downloading {url}")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "uplift-targeting (student portfolio project)"}
            )
            done = 0
            with (
                urllib.request.urlopen(request, timeout=timeout) as response,
                open(part, "wb") as out,
            ):
                expected = int(response.headers.get("Content-Length") or 0)
                next_note = 50 * MEGABYTE
                while chunk := response.read(MEGABYTE):
                    out.write(chunk)
                    done += len(chunk)
                    if done >= next_note:
                        say(f"  {done / MEGABYTE:.0f} MB")
                        next_note += 50 * MEGABYTE
            if expected and done != expected:
                raise OSError(f"received {done} bytes but the server announced {expected}")
            if done == 0:
                raise OSError("the server sent an empty file")
            part.replace(dest)
            say(f"Saved {dest} ({done / MEGABYTE:.0f} MB)")
            return dest
        except (OSError, urllib.error.URLError, ValueError) as e:
            problems.append(f"{url}: {e}")
            part.unlink(missing_ok=True)
            say(f"  failed: {e}")
    raise DownloadError(
        f"Could not download the data. Open {SOURCE_PAGE} (or {COPY_PAGE}) to get the file by "
        f"hand and save it as {dest}.\n" + "\n".join(problems)
    )


def sha256_of(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(MEGABYTE):
            digest.update(chunk)
    return digest.hexdigest()


def load(
    path: Path | str,
    *,
    sample_rows: int = 0,
    expected_rows: int | None = None,
    seed: int = 0,
    chunk_rows: int = 1_000_000,
) -> pd.DataFrame:
    """Read the file into memory using 4-byte features and 1-byte flags.

    With ``sample_rows`` set, each user is kept with the same chance, so the result is a fair random
    sample of about that many users (not the first rows of the file, which may be in some order).
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"{path} does not exist. Run: python -m uplift download")
    try:
        header = pd.read_csv(path, nrows=0)
    except (OSError, EOFError, ValueError, pd.errors.ParserError) as e:
        raise DataError(f"Cannot read {path}: {e}. Delete it and run the download again.") from e
    features = feature_columns(header.columns)
    flags = [TREATMENT, *OUTCOMES, *AFTER_THE_AD]
    missing = [c for c in flags if c not in header.columns]
    if missing or not features:
        raise DataError(
            f"{path} does not look like the Criteo uplift file. It should have columns f0, f1, ... "
            f"and {', '.join(flags)}; missing: {missing or 'f0, f1, ...'}."
        )
    columns = [*features, *flags]
    dtypes = {c: np.float32 for c in features} | {c: np.int8 for c in flags}

    keep = 1.0
    if sample_rows:
        if not expected_rows:
            raise DataError(
                "A sample needs the expected number of rows to work out the share to keep."
            )
        keep = min(1.0, sample_rows / expected_rows)
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    try:
        for chunk in pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=chunk_rows):
            if keep < 1.0:
                chunk = chunk[rng.random(len(chunk)) < keep]
            parts.append(chunk[columns])
    except (OSError, EOFError) as e:
        raise DataError(
            f"{path} is incomplete or damaged ({e}). Delete it and run the download again."
        ) from e
    except ValueError as e:
        raise DataError(f"{path} has values that are not numbers or flags: {e}") from e
    if not parts:
        raise DataError(f"{path} has no rows")
    return pd.concat(parts, ignore_index=True)


def split_indices(
    strata: np.ndarray, fractions: tuple[float, float, float], seed: int
) -> dict[str, np.ndarray]:
    """Cut users at random into train, valid and test.

    ``strata`` has one whole number per user (here: ad flag and outcomes combined). Users are
    shuffled and cut *inside* each stratum, so every part has the same mix of treated, control,
    visitors and buyers even for the rare ones. The same seed always gives the same cut.
    """
    train, valid, _ = fractions
    rng = np.random.default_rng(seed)
    order = np.argsort(strata, kind="stable")
    sorted_strata = strata[order]
    bounds = np.flatnonzero(np.diff(sorted_strata)) + 1
    parts: dict[str, list[np.ndarray]] = {"train": [], "valid": [], "test": []}
    for group in np.split(order, bounds):
        group = rng.permutation(group)
        a = int(round(train * len(group)))
        b = a + int(round(valid * len(group)))
        parts["train"].append(group[:a])
        parts["valid"].append(group[a:b])
        parts["test"].append(group[b:])
    return {name: np.sort(np.concatenate(chunks)) for name, chunks in parts.items()}
