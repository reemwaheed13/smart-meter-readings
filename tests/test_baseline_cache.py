"""eval.baseline's attacker-pool daily means: computed once per run across processes through the on-disk cache
(SMART_METER_BASELINE_CACHE, set by attacks.pipeline for its subprocesses), with results identical to computing
them afresh. Fake data only."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

import data
from attacks import pipeline
from eval import baseline


def _new_process():
    """What a fresh subprocess starts with: empty in-process caches."""
    baseline._daily_means.cache_clear()
    baseline._weekday_means.cache_clear()


@pytest.fixture
def counted(monkeypatch):
    """Counts the real computations. The pool is cut to 20 houses to keep the test fast (the key includes it)."""
    pool = data.attacker_houses()[:20]
    monkeypatch.setattr(baseline.data, "attacker_houses", lambda: list(pool))
    _new_process()
    calls = []
    real = baseline._compute_daily_means
    monkeypatch.setattr(baseline, "_compute_daily_means", lambda: calls.append(1) or real())
    yield calls
    _new_process()


def test_cached_daily_means_identical_to_fresh(tmp_path, monkeypatch, counted):
    monkeypatch.delenv(baseline.CACHE_ENV, raising=False)
    fresh = baseline._daily_means()                                   # no cache: the reference
    dates = data.valid_dates(data.attacker_houses()[:1], "train")[:5] + data.valid_dates(data.attacker_houses()[:1], "test")[:3]
    ref = {m: baseline.blind_guess(dates, m) for m in ("same_date", "weekday")}

    monkeypatch.setenv(baseline.CACHE_ENV, str(tmp_path))
    for _ in range(3):                                                # three "processes" in one run
        _new_process()
        got = baseline._daily_means()
        assert set(got) == set(fresh)
        for d, v in fresh.items():
            assert got[d].dtype == v.dtype and np.array_equal(got[d], v)
        for m in ("same_date", "weekday"):
            assert np.array_equal(baseline.blind_guess(dates, m), ref[m])
    assert len(counted) == 2                                          # the reference + the first cached process
    assert list(tmp_path.glob("_daily_means_*.npz")) == [baseline.daily_means_cache_path(tmp_path)]


def test_other_data_is_never_served_from_the_cache(tmp_path, monkeypatch, counted):
    monkeypatch.setenv(baseline.CACHE_ENV, str(tmp_path))
    baseline._daily_means()
    assert len(counted) == 1
    key = baseline.daily_means_key()
    other = {**key, "houses": "another attacker pool"}
    assert baseline.daily_means_cache_path(tmp_path, other) != baseline.daily_means_cache_path(tmp_path, key)
    # Even a file sitting at the other key's path is rejected: its stored key does not match.
    shutil.copy(baseline.daily_means_cache_path(tmp_path, key), baseline.daily_means_cache_path(tmp_path, other))
    monkeypatch.setattr(baseline, "daily_means_key", lambda: other)
    _new_process()
    baseline._daily_means()
    assert len(counted) == 2


def test_pipeline_subprocesses_share_the_cache(tmp_path, monkeypatch):
    seen = []

    def fake_run(cmd, **kw):
        seen.append(kw["env"].get(baseline.CACHE_ENV))
        return subprocess.CompletedProcess(cmd, 0, "[x] done\n", "")
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    aux = tmp_path / "aux"
    assert pipeline.run_subprocess("inverter", tmp_path / "L1_eps0_n5_nb0_r1.pt", tmp_path / "o", aux, "cpu")
    assert pipeline.run_subprocess("tsinverse", tmp_path / "L1_eps0_n5_nb0_r1.pt", tmp_path / "o", aux, "cpu")
    assert seen == [str(aux), str(aux)]
    # drop_aux removes a recording's aux sets, never the run's daily means.
    aux.mkdir()
    (aux / "L1_eps0_n5_nb0_r1__aux_0123.pt").write_bytes(b"x")
    keep = aux / "_daily_means_abcd.npz"
    keep.write_bytes(b"x")
    assert pipeline.drop_aux("L1_eps0_n5_nb0_r1.pt", aux) == [aux / "L1_eps0_n5_nb0_r1__aux_0123.pt"]
    assert keep.exists()
