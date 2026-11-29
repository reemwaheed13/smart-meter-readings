"""Blind guess: what you'd guess about a house WITHOUT attacking anything.

For a window with target date d (day d-1 + day d), the guess is the attacker pool's average day
for each of those two days:
    mode="weekday"   (default) average over the attacker pool's TRAIN days with the same weekday
    mode="same_date" average over the attacker pool on those exact dates (stronger: it also knows
                     the season and the weather). Report which one you used.

Uses only the data.py interface, so it works on the real data and on the fake stub.

The attacker pool's daily means are computed once per process (lru_cache). With SMART_METER_BASELINE_CACHE set
to a directory they are also kept there on disk, keyed by the data they come from (data source, attacker-pool
IDs, config.yaml data section, and the processed file's name / size / mtime on the real data), so separate
processes (attacks.pipeline runs one per attack per recording) compute them once per run. A file with another
key is ignored and recomputed. The values loaded are the computed arrays, bit for bit.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

import data

CACHE_ENV = "SMART_METER_BASELINE_CACHE"
CACHE_VERSION = "daily_means-1"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def daily_means_key() -> dict:
    """What the daily means depend on: the data source and the attacker pool's data."""
    import common
    key = {"version": CACHE_VERSION, "fake": bool(getattr(data, "FAKE", False)),
           "source": str(getattr(data, "SOURCE", "")), "houses": _sha(list(data.attacker_houses())),
           "data_config": _sha(common.load_config()["data"])}
    if not key["fake"]:
        import data_real
        f = Path(data_real.PROCESSED_FILE)
        st = f.stat()
        key["file"] = {"name": f.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    return key


def daily_means_cache_path(cache_dir: str | Path, key: dict | None = None) -> Path:
    key = daily_means_key() if key is None else key
    return Path(cache_dir) / f"_daily_means_{_sha(key)[:16]}.npz"


@lru_cache(maxsize=1)
def _daily_means() -> dict[str, np.ndarray]:
    """{date: attacker pool's mean day [48], scaled 0-1} for every date any window covers. Once per process;
    once per run across processes when SMART_METER_BASELINE_CACHE is set (see the module docstring)."""
    cache_dir = os.environ.get(CACHE_ENV)
    if not cache_dir:
        return _compute_daily_means()
    key = daily_means_key()
    path = daily_means_cache_path(cache_dir, key)
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                if json.loads(str(z["key"])) == json.loads(json.dumps(key)):
                    days = [str(d) for d in z["days"]]
                    return dict(zip(days, (np.array(r) for r in z["means"])))
        except Exception:
            pass                                  # unreadable or another key: recompute
    means = _compute_daily_means()
    path.parent.mkdir(parents=True, exist_ok=True)
    days = sorted(means)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, key=np.array(json.dumps(key)), days=np.array(days), means=np.stack([means[d] for d in days]))
    os.replace(tmp, path)
    return means


def _compute_daily_means() -> dict[str, np.ndarray]:
    """The daily means from the attacker pool through data.py (the slow part: every house, every split)."""
    sums, counts = {}, {}
    for h in data.attacker_houses():
        for split in ("train", "val", "test"):
            dates = data.valid_dates([h], split)
            if not dates:
                continue
            w = data.get_windows([h], dates, split)[0].numpy()        # [dates, 96]
            for ds, row in zip(dates, w):
                d = _dt.date.fromisoformat(ds)
                for day, half in ((d - _dt.timedelta(1), row[:48]), (d, row[48:])):
                    key = day.isoformat()
                    sums[key] = sums.get(key, 0) + half
                    counts[key] = counts.get(key, 0) + 1
    # day d-1 and day d of neighbouring windows are the same day: average each day's readings
    # over all the copies (every copy is identical, so this is just the per-day pool mean)
    return {k: sums[k] / counts[k] for k in sums}


@lru_cache(maxsize=1)
def _weekday_means() -> dict[int, np.ndarray]:
    train = set()
    for h in data.attacker_houses()[:50]:  # the train date range is the same for every house
        train |= set(data.valid_dates([h], "train"))
    train_days = {(_dt.date.fromisoformat(d) - _dt.timedelta(k)).isoformat() for d in train for k in (0, 1)}
    by_wd: dict[int, list] = {}
    for day, prof in _daily_means().items():
        if day in train_days:
            by_wd.setdefault(_dt.date.fromisoformat(day).weekday(), []).append(prof)
    return {wd: np.mean(v, axis=0) for wd, v in by_wd.items()}


def blind_guess(dates, mode: str = "weekday") -> np.ndarray:
    """Scaled 0-1 guesses [len(dates), 96], one per target date."""
    out = []
    for ds in dates:
        d = _dt.date.fromisoformat(str(ds))
        days = (d - _dt.timedelta(1), d)
        if mode == "same_date":
            prof = _daily_means()
            out.append(np.concatenate([prof[x.isoformat()] for x in days]))
        elif mode == "weekday":
            prof = _weekday_means()
            out.append(np.concatenate([prof[x.weekday()] for x in days]))
        else:
            raise ValueError("mode must be 'weekday' or 'same_date'")
    return np.stack(out).astype(np.float32)
