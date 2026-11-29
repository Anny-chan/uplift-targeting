"""Reading the file, downloading it, and cutting the users into train / valid / test."""

from __future__ import annotations

import functools
import gzip
import http.server
import threading

import numpy as np
import pandas as pd
import pytest

from uplift import data, synth
from uplift.data import DataError, DownloadError


def test_features_are_only_the_f_columns_in_number_order():
    columns = ["f10", "f2", "treatment", "exposure", "f0", "visit", "conversion", "feature", "f_1"]
    assert data.feature_columns(columns) == ["f0", "f2", "f10"]


@pytest.fixture
def csv_gz(tmp_path):
    df, _ = synth.make(5_000, seed=1)
    path = tmp_path / "users.csv.gz"
    df.to_csv(path, index=False, compression="gzip")
    return path, df


def test_loading_gives_back_the_same_users_in_small_types(csv_gz):
    path, df = csv_gz
    got = data.load(path)
    assert len(got) == len(df)
    assert set(got.columns) == set(df.columns)
    assert got["f0"].dtype == np.float32 and got["treatment"].dtype == np.int8
    assert np.allclose(got["f3"], df["f3"], atol=1e-5)
    assert np.array_equal(got["visit"], df["visit"])


def test_loading_in_chunks_changes_nothing(csv_gz):
    path, _ = csv_gz
    assert data.load(path, chunk_rows=700).equals(data.load(path))


def test_a_sample_is_random_not_the_first_rows(tmp_path):
    n = 20_000
    df = pd.DataFrame({f"f{i}": np.zeros(n, dtype=np.float32) for i in range(3)})
    df["f0"] = np.arange(n, dtype=np.float32)  # lets us see which rows were kept
    for name in ("treatment", "visit", "conversion", "exposure"):
        df[name] = 0
    path = tmp_path / "ordered.csv.gz"
    df.to_csv(path, index=False, compression="gzip")

    got = data.load(path, sample_rows=2_000, expected_rows=n, seed=5, chunk_rows=5_000)
    assert 1_700 < len(got) < 2_300
    assert 8_000 < got["f0"].mean() < 12_000  # spread over the whole file, not the first 10%
    again = data.load(path, sample_rows=2_000, expected_rows=n, seed=5, chunk_rows=5_000)
    assert got.equals(again)
    other = data.load(path, sample_rows=2_000, expected_rows=n, seed=6, chunk_rows=5_000)
    assert not got.equals(other)


def test_friendly_errors(tmp_path, csv_gz):
    path, _ = csv_gz
    with pytest.raises(DataError, match="download"):
        data.load(tmp_path / "nope.csv.gz")

    wrong = tmp_path / "wrong.csv.gz"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(wrong, index=False, compression="gzip")
    with pytest.raises(DataError, match="does not look like"):
        data.load(wrong)

    cut = tmp_path / "cut.csv.gz"
    cut.write_bytes(path.read_bytes()[:-400])
    with pytest.raises(DataError, match="incomplete or damaged"):
        data.load(cut)

    with pytest.raises(DataError, match="expected number of rows"):
        data.load(path, sample_rows=100)


def _strata(df):
    return (
        df["treatment"].to_numpy().astype(np.int64) * 4
        + df["visit"].to_numpy() * 2
        + df["conversion"].to_numpy()
    )


def test_the_split_covers_everyone_once(world):
    df, _ = world
    parts = data.split_indices(_strata(df), (0.6, 0.2, 0.2), seed=1)
    everyone = np.concatenate(list(parts.values()))
    assert len(everyone) == len(df)
    assert len(np.unique(everyone)) == len(df)  # nobody is in two parts
    assert abs(len(parts["train"]) / len(df) - 0.6) < 0.001
    assert abs(len(parts["valid"]) / len(df) - 0.2) < 0.001


def test_every_part_has_the_same_mix_even_for_rare_buyers(world):
    df, _ = world
    strata = _strata(df)
    parts = data.split_indices(strata, (0.6, 0.2, 0.2), seed=1)
    for stratum in np.unique(strata):
        in_stratum = strata == stratum
        total = in_stratum.sum()
        for name, share in (("train", 0.6), ("valid", 0.2), ("test", 0.2)):
            got = in_stratum[parts[name]].sum()
            assert abs(got - share * total) <= 2, (stratum, name)


def test_the_split_is_repeatable_and_depends_on_the_seed(world):
    df, _ = world
    a = data.split_indices(_strata(df), (0.6, 0.2, 0.2), seed=1)
    b = data.split_indices(_strata(df), (0.6, 0.2, 0.2), seed=1)
    c = data.split_indices(_strata(df), (0.6, 0.2, 0.2), seed=2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["test"], c["test"])


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A tiny web server on this computer, to try the download code without the internet."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    root = tmp_path / "www"
    root.mkdir()
    (root / "file.gz").write_bytes(gzip.compress(b"hello criteo\n" * 1000))

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/redirect/"):  # like Hugging Face: "it is over there"
                self.send_response(302)
                self.send_header("Location", "/file.gz")
                self.end_headers()
                return
            super().do_GET()

    handler = functools.partial(Quiet, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", root
    httpd.shutdown()


def test_download_tries_the_next_address_and_saves_the_file(server, tmp_path):
    base, root = server
    dest = tmp_path / "data" / "out.gz"
    messages = []
    got = data.download(dest, urls=(f"{base}/missing.gz", f"{base}/file.gz"), say=messages.append)
    assert got == dest and dest.read_bytes() == (root / "file.gz").read_bytes()
    assert not dest.with_name("out.gz.part").exists()
    assert any("failed" in m for m in messages)  # the first address was tried and reported


def test_download_follows_a_redirect_like_the_one_hugging_face_sends(server, tmp_path):
    base, root = server
    dest = tmp_path / "out.gz"
    data.download(dest, urls=(f"{base}/redirect/file.gz",), say=lambda m: None)
    assert dest.read_bytes() == (root / "file.gz").read_bytes()


def test_the_download_addresses_all_name_the_same_file():
    assert data.FILE_NAME == "criteo-research-uplift-v2.1.csv.gz"
    assert data.URLS[0].startswith("https://huggingface.co/datasets/criteo/")  # Criteo's own copy
    assert all(u.endswith("/" + data.FILE_NAME) for u in data.URLS)
    assert len(set(data.URLS)) == len(data.URLS)


def test_download_does_nothing_when_the_file_is_already_there(server, tmp_path):
    base, _ = server
    dest = tmp_path / "out.gz"
    dest.write_bytes(b"already here")
    data.download(dest, urls=(f"{base}/missing.gz",), say=lambda m: None)
    assert dest.read_bytes() == b"already here"


def test_download_failure_says_where_to_get_the_file_by_hand(server, tmp_path):
    base, _ = server
    dest = tmp_path / "out.gz"
    with pytest.raises(DownloadError, match=r"ailab\.criteo\.com.*huggingface\.co"):
        data.download(dest, urls=(f"{base}/missing.gz",), say=lambda m: None)
    assert not dest.exists() and not dest.with_name("out.gz.part").exists()


def test_the_fingerprint_of_a_file_is_its_sha256(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert data.sha256_of(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
