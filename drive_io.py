"""Drive-safe file handling for the full grid (README, "Full grid: Drive safety").

The shared folder MyDrive/smart-meter-fl is reached from other accounts through "anyone with the link" + a My Drive
shortcut. On those accounts a file or folder that a session creates is invisible to that same session for about 3
minutes. In the level-1 gate this broke the non-owner accounts ("Parent directory .../attack_outputs/_work/<rec> does
not exist", "No such file: aux_cache/shard{1,2}of3/_trainer_finished_*"). The rules this module implements:

  a. Per-session working files never go to Drive: they live under a local scratch folder (/content/scratch in Colab),
     and nothing is handed between processes through Drive. Only finished outputs go to Drive.
  b. The shared folders are created once, up front, by prepare_dirs (the notebooks' prepare cell, run once on
     account 1). Every other step only checks them (require_dirs) and stops with SharedFolderMissing if one is
     missing; it never creates a shared folder.
  c. A finished output is written on local disk first, then copied to Drive under its final name (Publisher.publish):
     straight to the final name (no temporary file on Drive, no rename there), replacing a file of that name in place
     (never creating a same-name copy). Its arrival is verified by waiting and retrying (up to 5 minutes), never by
     an immediate check that fails.
  d. find_duplicates lists same-name copies (files or folders) under the root; status and scoring refuse to run
     while there are any, and print their paths.
  f. The level-1 gate's leftovers (moved to ROOT/_duplicates/gate_leftovers/) and their old places
     (attacks/attack_outputs/_work/, attacks/aux_cache/) are never read or recreated. ROOT/_duplicates/ holds
     same-name copies by design and is skipped by the duplicate scan, as are the old leftover places.

A Drive API walk of the gate confirmed the cause: on the two non-owner accounts each session re-created its own
aux_cache/shard{i}of3 folder 19 times (~1.5-3 min apart) and two _work/<rec> folders twice, because a folder it had
just created was not yet visible to it; no folder was created concurrently by two accounts. Hence: steps never create
any folder on Drive (only prepare_dirs, on account 1), and every Drive write is a finished file copied into a folder
that already exists, verified with wait-and-retry.

Only the parent process of a step touches Drive; its subprocesses work on local copies.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Callable, Iterable

VERIFY_TIMEOUT_S = 300.0      # how long a file written to Drive may take to become visible (observed: ~3 min)
VERIFY_POLL_S = 10.0
# The level-1 gate's per-session files, left on Drive: ignored by everything (never read, not scanned).
LEFTOVER_GATE_DIRS = (("attacks", "attack_outputs", "_work"), ("attacks", "aux_cache"))
# Same-name copies by design (incl. the gate's leftovers, moved to _duplicates/gate_leftovers): never scanned or read.
DUPLICATES_DIR = "_duplicates"
# "name (1).ext" / "folder (2)": how Drive shows a second item with the same name in one folder.
_COPY = re.compile(r"^(?P<stem>.+?) \((?P<k>\d+)\)(?P<ext>\.[^ ]+)?$")


class SharedFolderMissing(RuntimeError):
    """A shared Drive folder does not exist: run the prepare cell on account 1 first."""


class DuplicatesFound(RuntimeError):
    """Same-name copies exist on Drive; status and scoring refuse to run."""


class NotVisible(RuntimeError):
    """A file written to Drive did not become visible within the wait."""


# --------------------------------------------------------------------------- folders

def require_dirs(dirs: Iterable[str | Path]) -> None:
    """Every shared folder must already exist; this never creates one (rule b)."""
    missing = [str(d) for d in dirs if not os.path.isdir(d)]
    if missing:
        raise SharedFolderMissing(
            "shared Drive folder(s) missing: " + ", ".join(missing) + ". Run the prepare cell (python -m eval.grid "
            "prepare) ONCE on account 1 (SHARD = 0), then run this step again. Steps never create shared folders.")


def wait_until(pred: Callable[[], bool], timeout_s: float = VERIFY_TIMEOUT_S, poll_s: float = VERIFY_POLL_S) -> bool:
    """Poll pred() until it is True or timeout_s has passed; True if it became True."""
    t0 = time.monotonic()
    while True:
        if pred():
            return True
        if time.monotonic() - t0 >= timeout_s:
            return False
        time.sleep(poll_s)


def prepare_dirs(root: str | Path, dirs: Iterable[str | Path], timeout_s: float = VERIFY_TIMEOUT_S,
                 poll_s: float = VERIFY_POLL_S) -> list[Path]:
    """The prepare step (rule b): create the shared folders under an existing root, then wait until each is visible.
    Returns the folders it created. The root itself (the shared folder, or its shortcut) is never created."""
    root = Path(root)
    if not root.is_dir():
        raise SharedFolderMissing(f"{root} does not exist: mount Drive and add the shared smart-meter-fl folder "
                                  "(or a shortcut to it named smart-meter-fl) to My Drive")
    made = []
    for d in map(Path, dirs):
        if not d.is_dir():
            d.mkdir(parents=True, exist_ok=True)
            made.append(d)
    dirs = [Path(d) for d in dirs]
    if not wait_until(lambda: all(d.is_dir() for d in dirs), timeout_s, poll_s):
        raise NotVisible("created but not visible after "
                         f"{timeout_s:g}s: {[str(d) for d in dirs if not d.is_dir()]}")
    return made


# --------------------------------------------------------------------------- publishing finished outputs

def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def visible_with_size(path: str | Path, size: int) -> bool:
    try:
        return os.stat(path).st_size == size
    except OSError:
        return False


class Publisher:
    """Copies finished outputs from local disk to Drive and verifies them (rule c).

    publish(src, dst) copies src straight to dst (open-and-write, so an existing visible file of that name is replaced
    in place and no temporary file or rename happens on Drive), then queues a verification: dst visible with src's
    size, polled until timeout_s after the copy. poll() checks the queue without blocking; wait_all() blocks until
    every queued file is verified and raises NotVisible for any that never appeared.

    The registry (a local JSON file) remembers what this session has published: publishing the same content again
    is a no-op (a re-run of a cell in the same session does not copy again, which could otherwise hit a file this
    session created and cannot see yet: Drive would then make a same-name copy). New content for a file published by
    this session is copied only once that file is visible, so it is replaced in place."""

    def __init__(self, registry: str | Path, timeout_s: float = VERIFY_TIMEOUT_S, poll_s: float = VERIFY_POLL_S,
                 log: Callable[[str], None] = print):
        self.registry = Path(registry)
        self.timeout_s, self.poll_s, self.log = float(timeout_s), float(poll_s), log
        self.done = json.loads(self.registry.read_text()) if self.registry.exists() else {}
        self.pending: dict[str, tuple[int, float]] = {}       # dst -> (size, deadline)
        self.failed: list[str] = []
        # Anything this session published that was never seen on Drive is verified again.
        for dst, e in self.done.items():
            if not e.get("verified"):
                self.pending[dst] = (int(e["size"]), time.monotonic() + self.timeout_s)

    def _save(self) -> None:
        self.registry.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.registry.with_name(self.registry.name + ".tmp")     # local disk: atomic replace is fine here
        tmp.write_text(json.dumps(self.done, indent=1, sort_keys=True))
        tmp.replace(self.registry)

    def publish(self, src: str | Path, dst: str | Path) -> bool:
        """Copy src to dst unless this session already published the same content there. True if copied."""
        src, dst = Path(src), Path(dst)
        if not dst.parent.is_dir():
            raise SharedFolderMissing(f"{dst.parent} does not exist: run the prepare cell on account 1 first")
        digest, size = sha256(src), src.stat().st_size
        prev = self.done.get(str(dst))
        if prev is not None and prev["sha256"] == digest:
            return False
        if prev is not None and not wait_until(lambda: os.path.exists(dst), self.timeout_s, self.poll_s):
            raise NotVisible(f"{dst}: published earlier in this session but still not visible after "
                             f"{self.timeout_s:g}s; not overwriting it (Drive would make a same-name copy)")
        shutil.copyfile(src, dst)
        self.done[str(dst)] = {"sha256": digest, "size": size, "t": time.time(), "verified": False}
        self._save()
        self.pending[str(dst)] = (size, time.monotonic() + self.timeout_s)
        return True

    def poll(self) -> list[str]:
        """Check the queued verifications once, without waiting. Returns the files verified now."""
        ok = []
        for dst, (size, deadline) in list(self.pending.items()):
            if visible_with_size(dst, size):
                ok.append(dst)
                del self.pending[dst]
                self.done[dst]["verified"] = True
            elif time.monotonic() > deadline:
                del self.pending[dst]
                self.failed.append(dst)
        if ok:
            self._save()
        return ok

    def wait_all(self) -> None:
        """Wait until every queued file is visible on Drive (each up to timeout_s after its copy)."""
        while self.pending:
            self.poll()
            if self.pending:
                time.sleep(self.poll_s)
        if self.failed:
            raise NotVisible(f"{len(self.failed)} file(s) copied to Drive never became visible within "
                             f"{self.timeout_s:g}s: {self.failed[:10]}")


# --------------------------------------------------------------------------- duplicates

def leftover_dirs(root: str | Path) -> list[Path]:
    """The gate's leftover places under root (ignored, never read or recreated)."""
    return [Path(root).joinpath(*parts) for parts in LEFTOVER_GATE_DIRS]


def ignored_dirs(root: str | Path) -> list[Path]:
    """Never scanned or read: ROOT/_duplicates/ (same-name copies by design) and the gate's old leftover places."""
    return [Path(root) / DUPLICATES_DIR] + leftover_dirs(root)


def copy_form(name: str) -> str | None:
    """The original name if `name` looks like a Drive same-name copy ("x (1).pt", "dir (2)"), else None."""
    m = _COPY.match(name)
    return None if m is None else m.group("stem") + (m.group("ext") or "")


def find_duplicates(root: str | Path, ignore: Iterable[str | Path] | None = None) -> list[str]:
    """Every same-name duplicate (file or folder) under root: two entries with the same name in one folder, or an
    entry named like Drive's copy of another ("x (1).pt", "folder (2)"). The ignored folders (default: ignored_dirs,
    i.e. ROOT/_duplicates/ and the gate's old leftover places) are not scanned. Sorted paths."""
    root = Path(root)
    skip = {os.path.normpath(str(p)) for p in (ignored_dirs(root) if ignore is None else ignore)}
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if os.path.normpath(os.path.join(dirpath, d)) not in skip]
        names = dirnames + filenames
        counts = collections.Counter(names)
        for name in names:
            if counts[name] > 1 or copy_form(name) is not None:
                found.append(os.path.join(dirpath, name))
    return sorted(set(found))


def refuse_duplicates(root: str | Path) -> None:
    """Raise DuplicatesFound (listing the paths) if find_duplicates finds anything."""
    dups = find_duplicates(root)
    if dups:
        raise DuplicatesFound(f"{len(dups)} same-name duplicate(s) on Drive under {root}; delete the extra copies "
                              "(keep one, with the plain name), wait 5 minutes, then run again:\n  "
                              + "\n  ".join(dups))
