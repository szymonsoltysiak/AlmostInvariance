"""Reproducibility manifest and run directory management.

Every run saves a manifest with the resolved config, seed, git commit + dirty
status, and software/hardware environment (plan "Reproducibility").
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone

import torch


def _git(cmd):
    try:
        return subprocess.check_output(["git"] + cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def git_status() -> dict:
    return {
        "commit": _git(["rev-parse", "HEAD"]),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_git(["status", "--porcelain"])),
        "dirty_files": (_git(["status", "--porcelain"]) or "").splitlines()[:20],
    }


def git_is_dirty() -> bool:
    return bool(_git(["status", "--porcelain"]))


class DirtyTreeError(RuntimeError):
    """Raised when a run marked ``final`` starts from an uncommitted tree."""


def require_clean_tree(final: bool, allow_dirty: bool = False):
    """Refuse to start a final run from a dirty working tree.

    Paper numbers must be reproducible from a named commit.  A run whose
    manifest says ``dirty: true`` cannot be regenerated, so it must never become
    a paper artifact.  ``allow_dirty`` exists for development only and is
    recorded in the manifest so such a run can never be mistaken for final.
    """
    if not final or allow_dirty:
        return
    if git_is_dirty():
        files = (_git(["status", "--porcelain"]) or "").splitlines()
        raise DirtyTreeError(
            "refusing to start a FINAL run from a dirty working tree: paper "
            "numbers must trace to a named commit.\n"
            + "\n".join("  " + f for f in files[:20])
            + ("\n  ..." if len(files) > 20 else "")
            + "\nCommit the changes, or pass --allow-dirty for a "
              "development run (which is then marked non-final and must not be "
              "used for paper artifacts).")


def environment() -> dict:
    import socket
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
    }
    # package versions, so a manifest pins the software that produced it
    pkgs = {}
    for name in ("numpy", "scipy", "sklearn", "pandas", "matplotlib", "h5py",
                 "pyarrow", "uproot", "awkward"):
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "?")
        except Exception:
            pkgs[name] = None
    env["packages"] = pkgs
    return env


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


class RunManifest:
    """Collects and writes the reproducibility manifest for one run."""

    def __init__(self, name: str, config: dict, seed: int, root: str = "runs",
                 final: bool = False, allow_dirty: bool = False):
        require_clean_tree(final, allow_dirty)
        self.name = name
        self.seed = seed
        self.timestamp = _timestamp()
        self.dir = os.path.join(root, f"{name}-{self.timestamp}")
        os.makedirs(self.dir, exist_ok=True)
        self.data = {
            "name": name,
            "timestamp": self.timestamp,
            "start_time": datetime.now(timezone.utc).isoformat(),
            "end_time": None,
            "seed": seed,
            "final": bool(final and not allow_dirty),
            "allow_dirty": bool(allow_dirty),
            "config": _to_plain(config),
            "git": git_status(),
            "env": environment(),
            "command": " ".join(sys.argv),
        }
        set_seed(seed)

    def path(self, *parts) -> str:
        p = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def save_json(self, obj, filename: str):
        with open(self.path(filename), "w") as f:
            json.dump(_to_plain(obj), f, indent=2)

    def write(self):
        """Write the manifest, stamping the time of this write.

        Experiments call this twice: once as soon as the run directory exists,
        so that a later failure cannot cost the run its provenance, and once on
        completion.  ``end_time`` therefore means *time of the most recent
        manifest write*, and it is only the run's end time for a run that
        finished.  A run that was interrupted keeps the early stamp, so
        ``end_time`` alone cannot be used to tell a killed run from a fast one
        -- presence of the results file is what distinguishes them, and
        ``validate-results`` reports run directories that have a manifest but
        no results.
        """
        self.data["end_time"] = datetime.now(timezone.utc).isoformat()
        self.save_json(self.data, "manifest.json")
        return self.dir


def _to_plain(obj):
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_plain(asdict(obj))
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (bytes,)):
        return obj.decode(errors="replace")
    return obj
