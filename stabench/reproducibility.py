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
    }


def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
    }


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

    def __init__(self, name: str, config: dict, seed: int, root: str = "runs"):
        self.name = name
        self.seed = seed
        self.timestamp = _timestamp()
        self.dir = os.path.join(root, f"{name}-{self.timestamp}")
        os.makedirs(self.dir, exist_ok=True)
        self.data = {
            "name": name,
            "timestamp": self.timestamp,
            "seed": seed,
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
