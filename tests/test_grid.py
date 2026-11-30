"""The full grid (eval/grid.py, eval/grid_extra.py) and its Drive safety (drive_io.py). Fake data only: a tiny grid
(one n, short T) with tiny attack settings.

LaggyDrive simulates the shared Drive folder as non-owner accounts see it: a file or folder created by this session
stays invisible for `delay` seconds (stat, listing and reading fail as if it did not exist), writing into a folder that
is still invisible fails ("Parent directory ... does not exist", as in the gate), and writing to or creating a name
whose existing entry is still invisible makes a same-name copy ("x (1).pt"), as Drive does. Every access inside
ROOT/_duplicates/ (where the gate's leftovers were moved) or the leftovers' old places, and any creation of those
places, is recorded as a violation; every folder created on the simulated Drive is recorded in dirs_made.
"""
from __future__ import annotations

import builtins
import csv
import errno
import hashlib
import io
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import common
import data
import drive_io
from attacks import learned_inverter, pipeline, ts_inverse
from attacks.recording import load_recording
from eval import grid
from eval import grid_extra as X
from eval import score_all
from train.app import CSV_COLUMNS, NORMS_COLUMNS
from train.env import machine_info
from train.recorder import recording_path, rounds_to_record

W = common.load_config()["experiment"]["windows_per_round"]
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")


# --------------------------------------------------------------------------- a simulated Drive

class _Scan:
    """os.scandir's iterator without the hidden entries (iteration, next() and the context manager, as os.walk and
    pathlib use it)."""

    def __init__(self, it, keep):
        self.it, self.keep = it, keep

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            e = next(self.it)
            if self.keep(e.path):
                return e

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.it.close()

    def close(self):
        self.it.close()


class LaggyDrive:
    def __init__(self, root: Path, delay: float, forbidden: list[Path] = ()):
        self.root = os.path.abspath(root)
        self.delay = delay
        self.forbidden = [os.path.abspath(p) for p in forbidden]
        self.created: dict[str, float] = {}
        self.duplicates: list[str] = []
        self.violations: list[str] = []
        self.dirs_made: list[str] = []
        self.parent_errors = 0
        self.on = False
        self.o = {"stat": os.stat, "lstat": os.lstat, "listdir": os.listdir, "scandir": os.scandir,
                  "open": builtins.open, "mkdir": os.mkdir, "replace": os.replace, "rename": os.rename,
                  "unlink": os.unlink, "remove": os.remove}

    # ---- helpers
    def _abs(self, p):
        return os.path.abspath(os.fspath(p))

    def under(self, p) -> bool:
        a = self._abs(p)
        return a == self.root or a.startswith(self.root + os.sep)

    def check(self, p, listing=False):
        if not self.on:
            return
        a = self._abs(p)
        for f in self.forbidden:
            if a.startswith(f + os.sep) or (listing and a == f):
                self.violations.append(a)
                raise PermissionError(errno.EACCES, "gate leftover accessed", a)

    def hidden(self, p) -> bool:
        if not self.on or not self.under(p):
            return False
        a, now = self._abs(p), time.monotonic()
        while True:
            t = self.created.get(a)
            if t is not None and now - t < self.delay:
                return True
            if a == self.root:
                return False
            a = os.path.dirname(a)

    def _real_exists(self, p) -> bool:
        try:
            self.o["stat"](p)
            return True
        except OSError:
            return False

    def _copy_name(self, p) -> str:
        d, name = os.path.split(self._abs(p))
        stem, ext = os.path.splitext(name)
        k = 1
        while self._real_exists(os.path.join(d, f"{stem} ({k}){ext}")):
            k += 1
        return os.path.join(d, f"{stem} ({k}){ext}")

    def _enoent(self, p, msg="No such file or directory"):
        return FileNotFoundError(errno.ENOENT, msg, os.fspath(p))

    # ---- the patched calls
    def stat(self, p, *a, **k):
        if not isinstance(p, int) and self.under(p):
            self.check(p)
            if self.hidden(p):
                raise self._enoent(p)
        return self.o["stat"](p, *a, **k)

    def lstat(self, p, *a, **k):
        if not isinstance(p, int) and self.under(p):
            self.check(p)
            if self.hidden(p):
                raise self._enoent(p)
        return self.o["lstat"](p, *a, **k)

    def listdir(self, p="."):
        if not isinstance(p, int) and self.under(p):
            self.check(p, listing=True)
            if self.hidden(p):
                raise self._enoent(p)
            return [n for n in self.o["listdir"](p) if not self.hidden(os.path.join(p, n))]
        return self.o["listdir"](p)

    def scandir(self, p="."):
        if not isinstance(p, int) and self.under(p):
            self.check(p, listing=True)
            if self.hidden(p):
                raise self._enoent(p)
            return _Scan(self.o["scandir"](p), lambda q: not self.hidden(q))
        return self.o["scandir"](p)

    def open(self, file, mode="r", *a, **k):
        if isinstance(file, int) or not self.under(file):
            return self.o["open"](file, mode, *a, **k)
        self.check(file)
        writing = any(c in mode for c in "wax+")
        if not writing:
            if self.hidden(file):
                raise self._enoent(file)
            return self.o["open"](file, mode, *a, **k)
        parent = os.path.dirname(self._abs(file))
        if self.hidden(parent) or not self._real_exists(parent):
            self.parent_errors += 1
            raise self._enoent(file, f"Parent directory {parent} does not exist")
        if self._real_exists(file):
            if self.hidden(file):                         # Drive: a second file with the same name
                dup = self._copy_name(file)
                self.duplicates.append(dup)
                f = self.o["open"](dup, mode, *a, **k)
                self.created[self._abs(dup)] = time.monotonic()
                return f
            return self.o["open"](file, mode, *a, **k)
        f = self.o["open"](file, mode, *a, **k)
        self.created[self._abs(file)] = time.monotonic()
        return f

    def mkdir(self, p, mode=0o777, *a, **k):
        if not self.under(p):
            return self.o["mkdir"](p, mode, *a, **k)
        self.check(p, listing=True)                     # recreating a forbidden place counts too
        if self.on:
            self.dirs_made.append(self._abs(p))
        parent = os.path.dirname(self._abs(p))
        if self.hidden(parent):
            self.parent_errors += 1
            raise self._enoent(p, f"Parent directory {parent} does not exist")
        if self._real_exists(p) and self.hidden(p):          # Drive: a second folder with the same name
            dup = self._copy_name(p)
            self.duplicates.append(dup)
            self.o["mkdir"](dup, mode)
            self.created[self._abs(dup)] = time.monotonic()
            return None
        self.o["mkdir"](p, mode, *a, **k)
        self.created[self._abs(p)] = time.monotonic()

    def _move(self, which, src, dst, *a, **k):
        if self.under(src):
            self.check(src)
            if self.hidden(src):
                raise self._enoent(src)
        if not self.under(dst):
            return self.o[which](src, dst, *a, **k)
        self.check(dst)
        parent = os.path.dirname(self._abs(dst))
        if self.hidden(parent):
            self.parent_errors += 1
            raise self._enoent(dst, f"Parent directory {parent} does not exist")
        existed = self._real_exists(dst)
        if existed and self.hidden(dst):
            dup = self._copy_name(dst)
            self.duplicates.append(dup)
            self.o[which](src, dup, *a, **k)
            self.created[self._abs(dup)] = time.monotonic()
            return None
        self.o[which](src, dst, *a, **k)
        if not existed:
            self.created[self._abs(dst)] = time.monotonic()

    def replace(self, src, dst, *a, **k):
        return self._move("replace", src, dst, *a, **k)

    def rename(self, src, dst, *a, **k):
        return self._move("rename", src, dst, *a, **k)

    def unlink(self, p, *a, **k):
        if self.under(p):
            self.check(p)
            if self.hidden(p):
                raise self._enoent(p)
        return self.o["unlink"](p, *a, **k)

    def install(self, monkeypatch):
        for name in ("stat", "lstat", "listdir", "scandir", "mkdir", "replace", "rename", "unlink"):
            monkeypatch.setattr(os, name, getattr(self, name))
        monkeypatch.setattr(os, "remove", self.unlink)
        monkeypatch.setattr(builtins, "open", self.open)
        monkeypatch.setattr(io, "open", self.open)
        self.on = True
        return self


# --------------------------------------------------------------------------- a tiny grid on fake data

def tiny_config(path: Path, T: int, attacks: bool = True) -> Path:
    """config.yaml with one n (5) and k (0), T[5] = T, and (attacks) tiny attack settings."""
    cfg = common.load_config()
    cfg["experiment"]["n"] = [5]
    cfg["experiment"]["neighbourhoods_k"] = [0]
    cfg["calibration"]["T"] = {5: T}
    if attacks:
        cfg["attacks"]["ts_inverse"].update(steps=4, aux_samples=16)
        cfg["attacks"]["ts_inverse"]["inversion_model"]["epochs"] = 1
        cfg["attacks"]["learned_inverter"].update(epochs=1, aux_samples=16)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def fake_recording(s, r: int) -> dict:
    """A recording like train/ writes for settings s and round r, without Flower. The round-1 model and the dates
    depend only on (n, k, round), as in training; the noise on (run_seed, round, house) only (the same standard normals
    at every eps, as LocalDpMod's client-seeded draws)."""
    houses = list(s.house_ids)
    valid = data.valid_dates(houses, "train")
    g = torch.Generator().manual_seed(s.run_seed * 100 + r)
    dates = [valid[i] for i in sorted(torch.randperm(len(valid), generator=g)[:W].tolist())]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s.run_seed * 10 + r)
        m = common.Model()
    true = data.get_windows(houses, dates, "train")
    raw = [common.local_update(m, true[h], s.lr) for h in range(s.n)]
    views = []
    for h in range(s.n):
        z = torch.randn(raw[h].shape, generator=torch.Generator().manual_seed(s.run_seed * 1000 + r * 50 + h))
        if s.level == 1:
            views.append(raw[h])
        elif s.level == 2:
            views.append(common.clip(raw[h], s.C) + s.sigma * z)
        else:
            views.append(common.clip(raw[h], s.C) + (s.sigma or 0.0) / np.sqrt(s.n) * z)
    sv = torch.stack(views).mean(0) if s.level == 3 else torch.stack(views)
    return {"level": s.level, "eps": s.eps, "n": s.n, "nb": s.k, "round": r, "server_view": sv, "view_is_sum": False,
            "global_model": m.state_dict(), "true_windows": true, "house_ids": houses, "dates": dates, "lr": s.lr,
            "C": s.C, "sigma": s.sigma, "round_time_s": 0.1, "bytes_per_house": 1000.0, "env": machine_info()}


def fake_run(s) -> None:
    """Stands in for train.run.run_resumable: writes every file of a complete run (train.run.run_files)."""
    for r in rounds_to_record(s.T):
        p = recording_path(s, r)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(fake_recording(s, r), p)
    s.logs_dir.mkdir(parents=True, exist_ok=True)
    with open(s.logs_dir / f"{s.run_name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for r in range(1, s.T + 1):
            w.writerow([r, 0.01, 0.5 + 0.01 * s.level + 0.001 * r, 1000 * s.level, r == 1, "" if s.level != 3 else 0])
    if s.level == 1:
        with open(s.logs_dir / f"{s.run_name}_norms.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(NORMS_COLUMNS)
            for r in range(1, s.T + 1):
                for h in s.house_ids:
                    w.writerow([r, h, 0.1])
    (s.logs_dir / f"{s.run_name}_test.json").write_text(json.dumps(
        {"round": s.T, "test_mae_kwh": 0.1 + 0.01 * s.level, "test_rmse_kwh": 0.2 + 0.01 * s.level,
         "clipping_range": s.clipping_range, "env": machine_info()}))


def train_on_drive(root: Path, cfg: Path) -> list[Path]:
    """As if the grid had been trained earlier (straight onto Drive, before the lag starts)."""
    for s in grid.grid_settings(root, cfg):
        fake_run(s)
    return grid.grid_recordings(root, cfg)


def tiny_runner(attack, p, out, aux, device):
    """Both attacks in-process (the gate's way), with the working directory's tiny settings."""
    if attack == "tsinverse":
        ts_inverse.attack_recording(p, out, ts_inverse.load_settings(), True, aux, device)
    else:
        learned_inverter.attack_recording(p, out, learned_inverter.load_settings(), aux, device)
    return True


def new_drive(root: Path) -> None:
    """The shared folder (its shortcut exists already), then the prepare step on account 1."""
    root.mkdir(parents=True, exist_ok=True)
    grid.prepare(root, timeout_s=5, poll_s=0.1)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A working directory with the tiny config.yaml (subprocesses read it from there)."""
    w = tmp_path / "work"
    cfg = tiny_config(w / "config.yaml", T=1)
    monkeypatch.chdir(w)
    return cfg


# --------------------------------------------------------------------------- the simulator itself

def test_simulator_reproduces_the_gate_failures(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    root.mkdir()
    lag = LaggyDrive(root, delay=60).install(monkeypatch)
    with pytest.raises(FileNotFoundError, match="Parent directory"):
        (root / "attacks" / "_work").mkdir(parents=True)            # attacks/ is made but invisible: the gate's error
    assert not (root / "attacks").exists()
    (root / "attacks").mkdir(exist_ok=True)                         # "exists" is False, so Drive makes a second one
    assert lag.duplicates and lag.duplicates[0].endswith("attacks (1)")
    with pytest.raises(FileNotFoundError, match="Parent directory"):
        (root / "attacks" / "x.pt").write_bytes(b"x")


def test_publisher_never_makes_a_same_name_copy(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    (root / "out").mkdir(parents=True)
    src = tmp_path / "local.txt"
    src.write_text("one")
    lag = LaggyDrive(root, delay=1.0).install(monkeypatch)
    pub = drive_io.Publisher(tmp_path / "reg.json", timeout_s=20, poll_s=0.1)
    assert pub.publish(src, root / "out" / "a.txt")
    assert not (root / "out" / "a.txt").exists()                    # not visible yet ...
    assert not pub.publish(src, root / "out" / "a.txt")             # ... and the same content is not copied again
    src.write_text("two")
    assert pub.publish(src, root / "out" / "a.txt")                 # new content: waits until visible, then in place
    pub.wait_all()
    assert (root / "out" / "a.txt").read_text() == "two" and lag.duplicates == []
    assert not drive_io.find_duplicates(root)
    # A new Publisher in the same session (a re-run of the cell) reads the registry: nothing is copied again.
    assert not drive_io.Publisher(tmp_path / "reg.json", timeout_s=20, poll_s=0.1).publish(src, root / "out" / "a.txt")
    with pytest.raises(drive_io.SharedFolderMissing):
        pub.publish(src, root / "missing" / "a.txt")
    assert not (root / "missing").exists()


def test_verification_waits_and_fails_only_after_the_timeout(tmp_path, monkeypatch):
    root = tmp_path / "drive"
    (root / "out").mkdir(parents=True)
    src = tmp_path / "x.bin"
    src.write_bytes(b"123")
    lag = LaggyDrive(root, delay=0.6).install(monkeypatch)
    pub = drive_io.Publisher(tmp_path / "reg.json", timeout_s=10, poll_s=0.1)
    pub.publish(src, root / "out" / "x.bin")
    assert pub.poll() == [] and pub.pending                          # an immediate check would fail: it waits
    t0 = time.monotonic()
    pub.wait_all()
    assert 0.3 < time.monotonic() - t0 < 5 and not pub.pending
    lag.delay = 60                                                   # a file that never shows up within the wait
    pub2 = drive_io.Publisher(tmp_path / "reg2.json", timeout_s=0.3, poll_s=0.1)
    pub2.publish(src, root / "out" / "y.bin")
    with pytest.raises(drive_io.NotVisible):
        pub2.wait_all()


# --------------------------------------------------------------------------- folders and duplicates

def test_steps_never_create_shared_folders(tmp_path, work):
    root = tmp_path / "drive"
    root.mkdir()
    with pytest.raises(drive_io.SharedFolderMissing, match="prepare cell"):
        grid.train_shard(root, tmp_path / "scratch", config_path=work, run=fake_run)
    with pytest.raises(drive_io.SharedFolderMissing, match="prepare cell"):
        grid.attack_shard(root, tmp_path / "scratch", config_path=work)
    assert os.listdir(root) == []
    assert grid.main(["attack", "--root", str(root), "--scratch", str(tmp_path / "s"), "--config", str(work),
                      "--allow-fake"]) == 5
    made = grid.prepare(root, timeout_s=5, poll_s=0.1)
    assert set(made) == set(grid.shared_dirs(root)) and all(d.is_dir() for d in made)
    assert grid.prepare(root, timeout_s=5, poll_s=0.1) == []                     # idempotent
    with pytest.raises(drive_io.SharedFolderMissing, match="shortcut"):
        grid.prepare(tmp_path / "no-such-root")


def test_duplicates_are_found_and_block_status_and_scoring(tmp_path, work, capsys):
    root = tmp_path / "drive"
    new_drive(root)
    train_on_drive(root, work)
    L = grid.layout(root)
    gl = root / "_duplicates" / "gate_leftovers"                    # copies by design: not scanned
    for name in ("aux_cache", "aux_cache (1)", "_work", "_work (1)"):
        (gl / name / "shard1of3").mkdir(parents=True)
        (gl / name / "shard1of3" / "x (1).pt").write_bytes(b"x")
    for d in drive_io.leftover_dirs(root):                            # nor are the leftovers' old places
        (d / "L1_eps0_n5_nb0_r1").mkdir(parents=True)
        (d / "L1_eps0_n5_nb0_r1" / "house_0 (1).pt").write_bytes(b"x")
    assert drive_io.find_duplicates(root) == []
    (L["attack_outputs"] / "L1_eps0_n5_nb0_r1__inverter (1).pt").write_bytes(b"x")
    (L["grid"] / "recordings (1)").mkdir()
    dups = drive_io.find_duplicates(root)
    assert dups == sorted([str(L["attack_outputs"] / "L1_eps0_n5_nb0_r1__inverter (1).pt"),
                           str(L["grid"] / "recordings (1)")])
    with pytest.raises(drive_io.DuplicatesFound, match="recordings \\(1\\)"):
        grid.status(root, work)
    assert grid.main(["status", "--root", str(root), "--config", str(work), "--allow-fake"]) == 4
    assert grid.main(["duplicates", "--root", str(root), "--config", str(work)]) == 4
    out = capsys.readouterr()
    assert "recordings (1)" in out.out + out.err and "ignored (same-name copies / gate leftovers" in out.out
    with pytest.raises(SystemExit) as e:
        score_all.main(["--recordings", str(L["recordings"]), "--attacks", str(L["attack_outputs"]), "--out",
                        str(tmp_path / "res"), "--drive-root", str(root), "--allow-missing"])
    assert e.value.code == 2 and "recordings (1)" in capsys.readouterr().err
    assert drive_io.copy_form("a (2).pt") == "a.pt" and drive_io.copy_form("dir (1)") == "dir"
    assert drive_io.copy_form("L1_eps0_n5_nb0_r1.pt") is None


# --------------------------------------------------------------------------- training

def test_train_shards_runs_j_mod_n_and_skips_complete_runs(tmp_path, work):
    root = tmp_path / "drive"
    new_drive(root)
    names = [s.run_name for s in grid.grid_settings(root, work)]
    assert names == ["L1_eps0_n5_nb0", "L2_eps1_n5_nb0", "L2_eps8_n5_nb0", "L3_eps1_n5_nb0", "L3_eps8_n5_nb0",
                     "L3_eps0_n5_nb0"]
    seen = {}
    for shard in range(4):
        def run(s, shard=shard):
            seen.setdefault(shard, []).append(s.run_name)
            fake_run(s)
        grid.train_shard(root, tmp_path / "scratch", shard, 4, work, run=run, timeout_s=5, poll_s=0.1)
    assert seen == {i: [names[j] for j in range(len(names)) if j % 4 == i] for i in range(4)}
    files = {p: sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    # Everything is complete on Drive now: a second pass trains nothing and changes nothing.
    for shard in range(4):
        res = grid.train_shard(root, tmp_path / "scratch2", shard, 4, work, run=lambda s: pytest.fail("trained"),
                               timeout_s=5, poll_s=0.1)
        assert res["trained"] == []
    assert {p: sha(p) for p in sorted(root.rglob("*")) if p.is_file()} == files


def test_training_succeeds_while_new_drive_files_are_invisible(tmp_path, work, monkeypatch):
    root = tmp_path / "drive"
    new_drive(root)
    s0 = grid.grid_settings(root, work)[0]
    fake_run(s0)                                                     # a partial run: its CSV log is missing
    (s0.logs_dir / f"{s0.run_name}.csv").unlink()
    lag = LaggyDrive(root, delay=1.5).install(monkeypatch)
    res = grid.train_shard(root, tmp_path / "scratch", 0, 1, work, run=fake_run, timeout_s=30, poll_s=0.1)
    assert len(res["trained"]) == 6 and lag.duplicates == [] and lag.parent_errors == 0
    assert lag.dirs_made == []                                       # the training step created no folder on Drive
    from train.run import is_complete
    assert all(is_complete(s) for s in grid.grid_settings(root, work))
    files = {p: sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    # The cell is run again at once in the same session, while its new files are still invisible: a run that looks
    # incomplete is redone locally, but nothing is copied again (same content) and no copy is made; it waits until the
    # files show up. (How many runs are still invisible when checked depends on timing: at least the first is.)
    lag.delay = 1.0
    for p in list(lag.created):
        lag.created[p] = time.monotonic()
    res = grid.train_shard(root, tmp_path / "scratch", 0, 1, work, run=fake_run, timeout_s=30, poll_s=0.1)
    assert 1 <= len(res["trained"]) <= 6 and res["trained"][0] == "L1_eps0_n5_nb0"
    assert len(res["trained"]) + len(res["skipped"]) == 6
    assert lag.duplicates == [] and lag.parent_errors == 0 and drive_io.find_duplicates(root) == []
    assert lag.dirs_made == []
    assert {p: sha(p) for p in sorted(root.rglob("*")) if p.is_file()} == files


# --------------------------------------------------------------------------- the attack shard plan

def _grid_names(cfg: dict) -> list[str]:
    T = cfg["calibration"]["T"]
    out = []
    for level, eps, n, k in grid.grid_runs(cfg):
        label = "0" if eps is None else f"{float(eps):g}"
        out += [f"L{level}_eps{label}_n{n}_nb{k}_r{r}.pt" for r in rounds_to_record(T[n])]
    return out


@pytest.mark.parametrize("N", [1, 2, 3, 4, 5])
def test_shard_plan_covers_every_recording_once_and_spreads_level3_n20(N, capsys):
    cfg = common.load_config()
    names = _grid_names(cfg)
    assert len(names) == 162 and len(set(names)) == 162
    plan = grid.shard_plan(names, N)
    flat = [x for p in plan for x in p]
    assert sorted(flat) == sorted(names) and len(flat) == len(set(flat))
    assert plan == grid.shard_plan(list(reversed(names)), N)          # depends only on the names
    for n in (5, 10, 20):
        counts = [sum(grid.parse_name(x) == (3, n) for x in p) for p in plan]
        assert max(counts) - min(counts) <= 1, (n, counts)
    est = [grid.shard_estimate([x for x in p if not x.startswith("L1_")]) for p in plan]
    assert max(e["trainer_s"] for e in est) - min(e["trainer_s"] for e in est) <= grid.trainer_cost(
        "L3_eps1_n20_nb0_r1.pt")["total"] + 1e-6
    if N == 3:
        for p in plan:
            mix = {}
            for x in p:
                mix[grid.parse_name(x)] = mix.get(grid.parse_name(x), 0) + 1
            assert mix == {(1, 5): 3, (1, 10): 3, (1, 20): 3, (2, 5): 6, (2, 10): 6, (2, 20): 6,
                           (3, 5): 9, (3, 10): 9, (3, 20): 9}
    grid.print_plan(plan, {x for x in names if x.startswith("L1_")})
    out = capsys.readouterr().out
    assert out.count("estimated: trainer") == N and "L3_eps1_n20_nb0_r1.pt" in out


def test_worker_cost_puts_the_long_level3_batch_on_its_own_worker():
    names = [Path(x) for x in _grid_names(common.load_config())]
    mine = [p for p in names if grid.parse_name(p.name)[0] > 1 and p.name.endswith("_r1.pt")]
    groups = pipeline.assign_workers(mine, 2, 0, grid.ts_cost)
    l3_20 = [k for k, g in enumerate(groups) for p in g if grid.parse_name(p.name) == (3, 20)]
    assert len(set(l3_20)) == 1
    assert all(grid.parse_name(p.name) == (3, 20) for p in groups[l3_20[0]])
    assert pipeline.assign_workers(mine, 2) == pipeline.assign_workers(mine, 2, 0, None)   # default unchanged


# --------------------------------------------------------------------------- attacks under the Drive lag

def test_attack_succeeds_while_new_drive_files_are_invisible(tmp_path, work, monkeypatch, capsys):
    """The whole attack step on a tiny grid with LaggyDrive on: every output reaches Drive under its final name, no
    same-name copy, no 'Parent directory does not exist', the gate's level-1 outputs are reused untouched, and the
    gate's leftovers are never read."""
    root, scratch = tmp_path / "drive", tmp_path / "scratch"
    new_drive(root)
    recs = train_on_drive(root, work)
    L = grid.layout(root)
    # The gate: level-1 outputs made straight on Drive with _work/ there and an aux cache on Drive: leftovers.
    l1 = [p for p in recs if p.name.startswith("L1_")]
    old_aux = L["attacks"] / "aux_cache" / "shard1of3"
    pipeline.attack_all(l1, L["attack_outputs"], old_aux, runner=tiny_runner)
    (old_aux / "_trainer_finished_1_2").write_text("")
    gate = {p: sha(p) for p in L["attack_outputs"].glob("L1_*")}
    assert len(gate) == 4 and (L["attack_outputs"] / "_work").is_dir()
    gl = root / "_duplicates" / "gate_leftovers"                    # moved away, as on the real Drive
    gl.mkdir(parents=True)
    shutil.move(str(L["attack_outputs"] / "_work"), str(gl / "_work"))
    shutil.move(str(L["attacks"] / "aux_cache"), str(gl / "aux_cache"))
    shutil.copytree(gl / "aux_cache", gl / "aux_cache (1)")

    lag = LaggyDrive(root, delay=1.5, forbidden=drive_io.ignored_dirs(root)).install(monkeypatch)
    res = grid.attack_shard(root, scratch, 0, 1, workers=2, trainers=1, device="cpu", config_path=work, poll_s=0.3,
                            timeout_s=60, verify_poll_s=0.2, monitor_s=0.5)
    assert res["failed"] == {"tsinverse": [], "inverter": []} and res["not_published"] == []
    assert lag.duplicates == [] and lag.parent_errors == 0 and lag.violations == []
    assert lag.dirs_made == []                                       # the attack step created no folder on Drive
    assert not any(d.exists() for d in drive_io.leftover_dirs(root))  # the old leftover places were not recreated
    assert set(res["timings"]) == {p.name for p in recs} - {p.name for p in l1}
    for t in res["timings"].values():
        assert t["aux_s"] > 0 and t["inversion_model_s"] > 0 and t["inverter_s"] > 0 and t["tsinverse_s"] > 0
    assert {p: sha(p) for p in L["attack_outputs"].glob("L1_*")} == gate          # reused, not redone
    have, total, missing = grid.status(root, work)
    assert (have, total, missing) == (12, 12, [])
    assert len(list(L["timing"].glob("shard0of1_*.csv"))) == 1
    util = json.loads(next(L["timing"].glob("shard0of1_*_utilisation.json")).read_text())
    assert util["cpu_cores"] == os.cpu_count() and util["trainers"] == 1
    out = capsys.readouterr().out
    assert "estimated: trainer" in out and "totals: aux sets" in out and "measured utilisation" in out
    # Nothing per-session went to Drive: no _work, aux sets or sentinels beyond the gate's leftovers.
    lag.on = False
    new = [p for p in root.rglob("*") if not any(str(p).startswith(str(d)) for d in drive_io.ignored_dirs(root))]
    lag.on = True
    assert not [p for p in new if "__aux_" in p.name or p.name.startswith("_trainer_finished")
                or p.name == "_work" or p.name.startswith("_daily_means")]

    # The same session runs the cell again at once: nothing is redone or copied again, still no duplicates.
    res = grid.attack_shard(root, scratch, 0, 1, workers=2, trainers=1, device="cpu", config_path=work, poll_s=0.3,
                            timeout_s=60, verify_poll_s=0.2, monitor_s=0.5)
    assert res["timings"] == {} and lag.duplicates == [] and lag.violations == [] and lag.dirs_made == []
    assert drive_io.find_duplicates(root) == []


def test_attack_resumes_when_only_one_attack_is_on_drive(tmp_path, work, monkeypatch):
    """After a dropped session the inverter's output may be on Drive while TS-Inverse's is not: only TS-Inverse runs."""
    root, scratch = tmp_path / "drive", tmp_path / "scratch"
    new_drive(root)
    recs = train_on_drive(root, work)
    L = grid.layout(root)
    p = next(x for x in recs if x.name.startswith("L2_eps1"))
    tiny_runner("inverter", p, L["attack_outputs"], tmp_path / "aux0", "cpu")
    for q in recs:                                                    # every other recording is finished
        if q != p:
            pipeline.attack_all([q], L["attack_outputs"], tmp_path / "aux1", runner=tiny_runner)
    before = sha(L["attack_outputs"] / f"{p.stem}__inverter.pt")
    res = grid.attack_shard(root, scratch, 0, 1, workers=1, device="cpu", config_path=work, poll_s=0.3,
                            timeout_s=30, verify_poll_s=0.2, monitor_s=0.5)
    assert res["failed"] == {"tsinverse": [], "inverter": []}
    t = res["timings"][p.name]
    assert t["inverter_s"] is None and t["inversion_model_s"] > 0
    assert sha(L["attack_outputs"] / f"{p.stem}__inverter.pt") == before
    assert pipeline.attack_done(p, L["attack_outputs"], "tsinverse")


def test_attack_refuses_to_overwrite_outputs_made_with_other_settings(tmp_path, work):
    root = tmp_path / "drive"
    new_drive(root)
    recs = train_on_drive(root, work)
    L = grid.layout(root)
    p = recs[0]
    tiny_runner("tsinverse", p, L["attack_outputs"], tmp_path / "aux", "cpu")
    js = L["attack_outputs"] / f"{p.stem}__tsinverse.json"
    d = json.loads(js.read_text())
    d["fingerprint"]["settings"]["lr"] = 0.5
    js.write_text(json.dumps(d))
    with pytest.raises(RuntimeError, match="other attack settings"):
        grid.attack_shard(root, tmp_path / "scratch", 0, 1, workers=1, device="cpu", config_path=work)


# --------------------------------------------------------------------------- 1 vs 2 trainers

def _trainer_outputs(tmp_path: Path, trainers: int, device: str, recs: list[Path]) -> dict:
    out, aux = tmp_path / f"out{trainers}", tmp_path / f"aux{trainers}"
    res = pipeline.attack_parallel(recs, out, aux, device, workers=2, trainers=trainers, poll_s=0.2)
    assert res["failed"] == {"tsinverse": [], "inverter": []}
    assert len(res["trainers"]) == min(trainers, len(recs))
    got = {}
    for p in recs:
        for a in grid.ATTACK_NAMES:
            got[(p.name, a)] = torch.load(pipeline.output_path(p, out, a), weights_only=True)["rebuilt"]
        part = torch.load(ts_inverse.output_paths(p, out)[2] / "inversion_model.pt", weights_only=True)
        got[(p.name, "inversion_model")] = part["state"]
    return got


def _same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], dict):
            for name in a[k]:
                assert torch.equal(a[k][name], b[k][name]), (k, name)
        else:
            assert torch.equal(a[k], b[k]), k


def _trainer_test(tmp_path, work, monkeypatch, device):
    root = tmp_path / "drive"
    new_drive(root)
    recs = train_on_drive(root, work)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):                 # bit-reproducible CPU kernels (README)
        monkeypatch.setenv(var, "1")
    one = _trainer_outputs(tmp_path, 1, device, recs)
    two = _trainer_outputs(tmp_path, 2, device, recs)
    _same(one, two)


def test_outputs_identical_with_1_and_2_trainers(tmp_path, work, monkeypatch):
    """Every seed depends on the recording only, so which trainer process handles a recording does not matter: the
    rebuilt windows of both attacks and the inversion models are bit-identical with 1 and 2 trainers."""
    _trainer_test(tmp_path, work, monkeypatch, "cpu")


@needs_cuda
def test_outputs_identical_with_1_and_2_trainers_cuda(tmp_path, work, monkeypatch):
    """The same on the GPU runtime (notebooks/grid_attack.ipynb runs it before TRAINERS > 1 is allowed)."""
    _trainer_test(tmp_path, work, monkeypatch, "cuda")


# --------------------------------------------------------------------------- scoring, figures, tables, extras

def _fake_outputs(recs: list[Path], out: Path, seed: int = 0) -> None:
    """Attack outputs without running the attacks: the true windows with noise (inverter) or blind-ish (tsinverse)."""
    g = torch.Generator().manual_seed(seed)
    for p in recs:
        rec = load_recording(p)
        tw = rec["true_windows"]
        for a, scale in (("inverter", 0.05), ("tsinverse", 0.3)):
            rb = (tw + scale * torch.randn(tw.shape, generator=g)).clamp(0, 1)
            if rec["level"] == 3:
                rb = rb.reshape(-1, tw.shape[-1])[torch.randperm(rb.shape[0] * rb.shape[1], generator=g)]
            torch.save({"rebuilt": rb.contiguous()}, out / f"{p.stem}__{a}.pt")
            (out / f"{p.stem}__{a}.json").write_text("{}")


def test_score_figures_tables_and_extras(tmp_path, monkeypatch, capsys):
    w = tmp_path / "work"
    cfg_path = tiny_config(w / "config.yaml", T=3, attacks=False)
    monkeypatch.chdir(w)
    root, scratch = tmp_path / "drive", tmp_path / "scratch"
    new_drive(root)
    recs = train_on_drive(root, cfg_path)
    L = grid.layout(root)
    _fake_outputs(recs, L["attack_outputs"])
    lag = LaggyDrive(root, delay=0.5, forbidden=drive_io.ignored_dirs(root)).install(monkeypatch)

    assert grid.score(root, scratch, cfg_path, timeout_s=20, poll_s=0.1)
    md = (L["results"] / "summary.md").read_text()
    assert "Upper-bound scores" in md and "TRUE data" in md and "Home/away bal. acc." in md and "Rise error" in md
    assert "at most 2 standard errors" in md
    assert len(pd.read_csv(L["results"] / "per_window.csv")) == 2 * len(recs) * 5 * W
    assert not grid.score(root, scratch, cfg_path, timeout_s=20, poll_s=0.1)       # complete: skipped

    figs = grid.figures(root, scratch, cfg_path, timeout_s=20, poll_s=0.1)
    names = {f.name for f in figs}
    assert {"fig_attack_vs_houses_first.png", "fig_attack_vs_houses_middle.png", "fig_attack_vs_houses_last.png",
            "fig_exposure.png", "exposure.csv"} <= names
    assert all((L["results"] / n).stat().st_size > 0 for n in names)

    tabs = {f.name for f in grid.tables(root, scratch, cfg_path, timeout_s=20, poll_s=0.1)}
    assert {"forecast.csv", "forecast.md", "forecast.tex", "privacy_table.csv", "privacy.tex", "running_cost.csv",
            "running_cost.md", "running_cost.tex"} <= tabs
    rc = pd.read_csv(L["results"] / "running_cost.csv")
    assert list(rc["level"]) == [1, 2, 3] and list(rc["runs"]) == [1, 2, 3]
    l1 = rc[rc["level"] == 1].iloc[0]
    assert l1["median_round_time_s"] == pytest.approx(0.5 + 0.01 + 0.0025)        # median of rounds 2..3
    assert machine_info()["cpu_model"] in (L["results"] / "running_cost.md").read_text()
    assert "\\begin{tabular}" in (L["results"] / "forecast.tex").read_text()

    core = {p.name: sha(p) for p in L["results"].iterdir()}
    files = {f.name for f in X.run(root, scratch, cfg_path, timeout_s=20, poll_s=0.1)}
    assert {"noise_audit.csv", "feasible_per_house.csv", "feasible_summary.csv", "exposure_distinctiveness.csv",
            "fig_extra_exposure_vs_distinctiveness.png", "cost_vs_protection.csv", "fig_extra_cost_vs_protection.png",
            "trend_level3.csv", "extra.tex", "extra.md"} <= files
    assert {p.name: sha(p) for p in L["results"].iterdir()} == core                 # the core results are untouched
    assert X.LABEL in (L["extra"] / "extra.md").read_text() and X.LABEL in (L["extra"] / "extra.tex").read_text()
    audit = pd.read_csv(L["extra"] / "noise_audit.csv")
    assert len(audit) == 2
    assert np.allclose(audit["ratio_measured_to_predicted"], 1.0, atol=0.05)       # the fake noise follows the model
    f = pd.read_csv(L["extra"] / "feasible_summary.csv")
    assert (f["smape_feasible"] >= f["smape_best"] - 1e-9).all()                    # the best case is a bound
    assert lag.duplicates == [] and lag.violations == [] and lag.dirs_made == []
    assert drive_io.find_duplicates(root) == []


def test_noise_audit_stops_when_round1_differs(tmp_path, monkeypatch):
    w = tmp_path / "work"
    cfg_path = tiny_config(w / "config.yaml", T=1, attacks=False)
    monkeypatch.chdir(w)
    root = tmp_path / "drive"
    new_drive(root)
    recs = train_on_drive(root, cfg_path)
    p = next(x for x in recs if x.name == "L2_eps8_n5_nb0_r1.pt")
    rec = torch.load(p, weights_only=True)
    rec["dates"] = list(reversed(rec["dates"]))
    torch.save(rec, p)
    with pytest.raises(X.NoiseAuditMismatch, match="L2_eps1_n5_nb0_r1.pt vs L2_eps8_n5_nb0_r1.pt: dates differ"):
        X.noise_audit(grid.layout(root)["recordings"], common.load_config(cfg_path))


def test_feasible_scoring_by_hand(monkeypatch):
    """The attacker pairs windows with dates through the same-date guesses only. Here the guesses are house 0's true
    windows, so the pairing is exact. Levels 1-2: house 0's windows, shuffled, score 0. Level 3: no house assignment, so
    house h's score on date d is the mean sMAPE of that date's n windows against its true window."""
    from eval import metrics as M
    houses = data.get_neighbourhood(5, 0)[:2]
    dates = data.valid_dates(houses, "train")[10:10 + W]
    true = data.get_windows(houses, dates, "train")
    true[1] = (true[0] * 1.02).clamp(0, 1)                               # house 1: close to house 0, date by date
    monkeypatch.setattr(X, "blind_guess", lambda ds, mode: true[0].numpy().astype(np.float32))
    rec = {"level": 1, "n": 2, "nb": 0, "round": 1, "eps": None, "true_windows": true, "dates": dates,
           "house_ids": houses}
    rows = X.feasible_one(rec, true[:, [2, 0, 3, 1]], "inverter")
    assert rows[0]["smape_feasible"] == pytest.approx(0.0, abs=1e-9) and rows[0]["smape_blind"] == pytest.approx(0.0)
    assert rows[1]["smape_feasible"] == pytest.approx(0.0, abs=1e-9)
    rows3 = X.feasible_one({**rec, "level": 3}, torch.cat([true[1], true[0]]), "tsinverse")
    t = data.unscale(true.numpy().astype(float))
    for h in (0, 1):
        want = np.mean([np.mean([M.smape(t[0, d], t[h, d]), M.smape(t[1, d], t[h, d])]) for d in range(W)])
        assert rows3[h]["smape_feasible"] == pytest.approx(want, rel=1e-9) and want > 0
    trend = X.ols_slope([5, 5, 10, 10, 20, 20], [1, 1.2, 2, 2.2, 4, 4.2])
    assert trend["slope"] == pytest.approx(0.2, rel=1e-6) and trend["se"] < 0.01 and trend["points"] == 6
    assert np.isnan(X.ols_slope([5, 5, 5], [1, 2, 3])["slope"])          # one n only: no slope
