"""Dataset-agnostic sequential LiDAR object interface (plan Experiment A).

The flagship analyses (A1-A5) need, per observation of a tracked object:

* a point cloud crop in the object's local frame,
* a track identity and a time index,
* the covariates the plan requires for confounder control (§21): point count,
  sensor range, box dimensions, visibility, track length.

Keeping that behind one interface means the analysis code never touches a
vendor-specific schema, and a second LiDAR source can be added as a backend
without touching any experiment.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np
import torch


@dataclass
class ObjectObservation:
    """One observation of one tracked object at one timestamp.

    ``points`` is in the **object-centred, gravity-aligned** frame: the box
    centre is at the origin and roll/pitch are removed, so the only remaining
    group nuisance is yaw (plan §4.2).  ``yaw_gt`` is the annotated box heading
    in that frame, retained for diagnostics only -- it is never an input to any
    canonicalization method.
    """
    example_id: str
    track_id: str
    log_id: str
    time_index: int
    timestamp: int
    points: np.ndarray            # (n, 3) float32, object-centred, yaw-nuisance
    n_points: int
    range_m: float                # distance from sensor origin to box centre
    box_dims: tuple               # (length, width, height) metres
    yaw_gt: float                 # annotated heading (radians), diagnostics only
    category: str
    num_lidar_points_in_box: int  # dataset-reported visibility proxy
    track_length: int = 0         # filled in once the whole track is known
    extra: dict = field(default_factory=dict)

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("points")
        return d


class SequentialLidarObjects:
    """A cached collection of object observations grouped into tracks.

    Backends (e.g. :mod:`stabench.datasets.waymo`) produce these; the experiment
    code consumes only this class.  Observations are stored as one ``.npz`` per
    log plus a JSON metadata index, so the expensive decode happens once (plan
    §4.1: "Cache processed object crops so subsequent experiments do not
    repeatedly decode the entire dataset").
    """

    def __init__(self, cache_dir: str, dataset: str, version: str, split: str):
        self.cache_dir = cache_dir
        self.dataset = dataset
        self.version = version
        self.split = split
        self.index_path = os.path.join(cache_dir, "index.json")
        self._index = None

    # -- writing -----------------------------------------------------------
    def write_log(self, log_id: str, observations: list[ObjectObservation]):
        """Persist one log's observations; returns the number written."""
        if not observations:
            return 0
        os.makedirs(self.cache_dir, exist_ok=True)
        # fill track_length now that the log is complete
        lengths: dict[str, int] = {}
        for o in observations:
            lengths[o.track_id] = lengths.get(o.track_id, 0) + 1
        for o in observations:
            o.track_length = lengths[o.track_id]
        path = os.path.join(self.cache_dir, f"{log_id}.npz")
        np.savez_compressed(
            path,
            points=np.concatenate([o.points for o in observations], axis=0),
            offsets=np.cumsum([0] + [o.n_points for o in observations]),
            meta=json.dumps([o.meta() for o in observations]),
        )
        return len(observations)

    # -- reading -----------------------------------------------------------
    def logs(self) -> list[str]:
        if not os.path.isdir(self.cache_dir):
            return []
        return sorted(f[:-4] for f in os.listdir(self.cache_dir)
                      if f.endswith(".npz"))

    def build_index(self, force=False) -> dict:
        """Aggregate every cached log's metadata into one index (no point data)."""
        if self._index is not None and not force:
            return self._index
        if os.path.exists(self.index_path) and not force:
            with open(self.index_path) as f:
                self._index = json.load(f)
                return self._index
        rows = []
        for log in self.logs():
            with np.load(os.path.join(self.cache_dir, f"{log}.npz"),
                         allow_pickle=False) as z:
                rows.extend(json.loads(str(z["meta"])))
        self._index = {"dataset": self.dataset, "version": self.version,
                       "split": self.split, "n_observations": len(rows),
                       "n_logs": len(self.logs()), "observations": rows}
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self.index_path, "w") as f:
            json.dump(self._index, f)
        return self._index

    def load_log(self, log_id: str):
        """Return ``(list_of_point_arrays, list_of_meta_dicts)`` for one log."""
        with np.load(os.path.join(self.cache_dir, f"{log_id}.npz"),
                     allow_pickle=False) as z:
            pts, off = z["points"], z["offsets"]
            meta = json.loads(str(z["meta"]))
        return [pts[off[i]:off[i + 1]] for i in range(len(meta))], meta

    def tracks(self, log_id: str, min_length: int = 1):
        """Yield ``(track_id, [points], [meta])`` in chronological order.

        Chronological ordering is required by A3: an out-of-order track would
        fabricate spurious pose increments.
        """
        pts, meta = self.load_log(log_id)
        by_track: dict[str, list[int]] = {}
        for i, m in enumerate(meta):
            by_track.setdefault(m["track_id"], []).append(i)
        for tid, idxs in by_track.items():
            idxs.sort(key=lambda i: meta[i]["timestamp"])
            if len(idxs) < min_length:
                continue
            yield tid, [pts[i] for i in idxs], [meta[i] for i in idxs]


def resample_cloud(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Resample a variable-size crop to exactly ``n`` points.

    Real LiDAR crops have wildly varying point counts (a few to thousands) while
    the benchmark's metric code is written for fixed ``(B, N, 3)`` batches.
    Sampling **with** replacement when short and without when long preserves the
    empirical point distribution -- and therefore the covariance and every
    degeneracy score built on it -- whereas zero-padding would drag the
    covariance toward the origin and corrupt ``s_yaw``.

    The true ``n_points`` is always retained separately as a covariate, because
    the plan requires controlling for it (§21).
    """
    m = points.shape[0]
    if m == 0:
        return np.zeros((n, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)
    idx = (rng.choice(m, n, replace=False) if m >= n
           else np.concatenate([np.arange(m), rng.choice(m, n - m, replace=True)]))
    return points[idx].astype(np.float32)


def batch_observations(point_list, n_points: int = 256, device=None, seed: int = 0):
    """Stack variable-size crops into a ``(B, n_points, 3)`` tensor."""
    arr = np.stack([resample_cloud(p, n_points, seed=seed + i)
                    for i, p in enumerate(point_list)])
    t = torch.from_numpy(arr)
    return t.to(device) if device else t
