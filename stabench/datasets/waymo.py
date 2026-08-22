"""Waymo Open Dataset **v2.0.1** perception backend (plan Experiment A).

Why v2 rather than v1.4
-----------------------
v2 ships the perception dataset as *modular Parquet* components, so this reader
needs only ``pyarrow``.  The v1.4 route requires ``waymo-open-dataset-tf``,
which pins specific TensorFlow builds and is a genuine install-failure risk.
The underlying sensor data is identical.

Access
------
The bucket is licence-gated: anonymous access returns HTTP 401/403.  Accept the
licence at <https://waymo.com/open/licensing/> and authenticate, then this
module shells out to the ``gcloud`` CLI (auth, retries and resumable transfers
are its job, not ours).

Components used (camera imagery is deliberately never fetched -- it is the bulk
of the dataset and irrelevant to a LiDAR canonicalization study):

``lidar``             range images per laser
``lidar_box``         3D boxes with ``laser_object_id`` (the track id),
                      ``num_lidar_points_in_box`` (visibility), type, heading
``lidar_calibration`` extrinsic + beam inclinations (needed to unproject)
``lidar_pose``        per-pixel pose of the top laser (ego-motion compensation)
``vehicle_pose``      world-from-vehicle transform per frame
``stats``             weather / time-of-day, for stratification

Range-image unprojection
------------------------
v2 stores LiDAR as range images, so Cartesian points must be reconstructed.  The
conversion is the standard one (beam inclination per row, azimuth per column,
azimuth corrected by the extrinsic yaw, then the extrinsic transform; for the
top laser the per-pixel pose additionally removes rolling-shutter ego motion).

Sign and ordering conventions in that conversion are easy to get subtly wrong,
so this module does **not** ask to be trusted: :func:`verify_extraction`
cross-checks the extracted per-box point counts against Waymo's own
``num_lidar_points_in_box`` annotation.  That is an independent ground truth
computed by the dataset authors, and agreement on it validates inclination
order, azimuth direction, extrinsic application and box containment at once.
No cached data is used for science before that check passes.
"""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import subprocess

import numpy as np

from .lidar_objects import ObjectObservation, SequentialLidarObjects

DATA_ROOT = os.environ.get("STABENCH_DATA", "data")
WAYMO_VERSION = "2.0.1"
GCS_BUCKET = "waymo_open_dataset_v_2_0_1"
LICENSE_URL = "https://waymo.com/open/licensing/"

COMPONENTS = ("lidar", "lidar_box", "lidar_calibration", "lidar_pose",
              "vehicle_pose", "stats")

# laser ids
LASER_TOP, LASER_FRONT, LASER_SIDE_LEFT, LASER_SIDE_RIGHT, LASER_REAR = 1, 2, 3, 4, 5
LASER_NAMES = {1: "TOP", 2: "FRONT", 3: "SIDE_LEFT", 4: "SIDE_RIGHT", 5: "REAR"}

# object types
TYPE_UNKNOWN, TYPE_VEHICLE, TYPE_PEDESTRIAN, TYPE_SIGN, TYPE_CYCLIST = 0, 1, 2, 3, 4
TYPE_NAMES = {0: "UNKNOWN", 1: "VEHICLE", 2: "PEDESTRIAN", 3: "SIGN", 4: "CYCLIST"}


# --------------------------------------------------------------------------
# GCS access
# --------------------------------------------------------------------------

def gcloud_bin() -> str:
    """Locate the gcloud CLI (installed locally if not on PATH)."""
    for cand in (shutil.which("gcloud"),
                 os.path.expanduser("~/google-cloud-sdk/bin/gcloud"),
                 "/usr/bin/gcloud"):
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        "gcloud CLI not found. Install the Google Cloud SDK, then run "
        "'gcloud auth application-default login' after accepting the Waymo "
        f"licence at {LICENSE_URL}")


def check_access(split="validation") -> dict:
    """Verify the Waymo bucket is readable; returns a diagnostic dict.

    Called before any download so a licence/auth problem surfaces as one clear
    message rather than as a confusing partial run.
    """
    gc = gcloud_bin()
    uri = f"gs://{GCS_BUCKET}/{split}/vehicle_pose/"
    p = subprocess.run([gc, "storage", "ls", uri],
                       capture_output=True, text=True, timeout=180)
    ok = p.returncode == 0 and bool(p.stdout.strip())
    return {"ok": ok, "uri": uri, "returncode": p.returncode,
            "stdout_head": p.stdout[:400], "stderr_head": p.stderr[:600],
            "hint": None if ok else
            (f"Accept the licence at {LICENSE_URL} with a Google account, then "
             f"run:  {gc} auth application-default login")}


def list_segments(split="validation", component="vehicle_pose") -> list[str]:
    """List segment ids available for a split (via a cheap component)."""
    gc = gcloud_bin()
    uri = f"gs://{GCS_BUCKET}/{split}/{component}/"
    p = subprocess.run([gc, "storage", "ls", uri],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"listing {uri} failed:\n{p.stderr[:800]}")
    out = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.endswith(".parquet"):
            out.append(os.path.basename(line)[:-len(".parquet")])
    return sorted(out)


def download_segment(segment: str, split="validation", root=DATA_ROOT,
                     components=COMPONENTS) -> dict:
    """Download one segment's components. Returns ``{component: local_path}``."""
    gc = gcloud_bin()
    dest_root = os.path.join(root, "waymo", WAYMO_VERSION, split)
    paths = {}
    for comp in components:
        dest_dir = os.path.join(dest_root, comp)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, f"{segment}.parquet")
        if not os.path.exists(dest):
            uri = f"gs://{GCS_BUCKET}/{split}/{comp}/{segment}.parquet"
            p = subprocess.run([gc, "storage", "cp", uri, dest],
                               capture_output=True, text=True, timeout=3600)
            if p.returncode != 0:
                raise RuntimeError(f"download {uri} failed:\n{p.stderr[:800]}")
        paths[comp] = dest
    return paths


# --------------------------------------------------------------------------
# parquet helpers
# --------------------------------------------------------------------------

def _read(path, columns=None, laser=None):
    """Read a component, optionally projecting columns and filtering by laser.

    Column projection matters: the ``lidar`` component carries two range-image
    returns per row and reading both when only one is needed doubles the I/O.
    """
    import pyarrow.parquet as pq
    if columns is not None:
        avail = pq.ParquetFile(path).schema_arrow.names
        keep = [c for c in avail
                if c in columns or any(c.endswith(x) for x in columns)]
        t = pq.read_table(path, columns=keep or None)
    else:
        t = pq.read_table(path)
    if laser is not None and "key.laser_name" in t.column_names:
        import pyarrow.compute as pc
        t = t.filter(pc.equal(t.column("key.laser_name"), laser))
    return t


def _col(table, name):
    """Fetch a column by exact name, or by suffix match (v2 names are long)."""
    names = table.column_names
    if name in names:
        return table.column(name)
    hits = [n for n in names if n.endswith(name)]
    if len(hits) == 1:
        return table.column(hits[0])
    raise KeyError(f"column '{name}' not found; candidates={hits[:6]} "
                   f"of {len(names)} columns")


def _nested_values(cell):
    """Flatten a possibly nested pyarrow list scalar to a 1-D numpy array.

    Goes through the Arrow buffers rather than ``as_py()``: a single range image
    holds ~680k floats, and converting that through Python objects costs ~1.6 s
    per image, i.e. tens of minutes per segment.  The buffer path is ~300x
    faster and bit-identical.
    """
    # fast path: Arrow list scalar -> child array -> numpy buffer
    arr = getattr(cell, "values", None)
    if arr is not None:
        try:
            while True:
                child = getattr(arr, "values", None)
                if child is None or not hasattr(child, "to_numpy"):
                    break
                # a ListArray's .values is the flattened child; a numeric
                # array's .values is absent, which terminates the descent
                if arr.type.num_fields == 0 and not str(arr.type).startswith("list"):
                    break
                arr = child
            return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64)
        except (AttributeError, TypeError, ValueError):
            pass
    # slow, general fallback
    v = cell.as_py() if hasattr(cell, "as_py") else cell
    out = []

    def rec(x):
        if isinstance(x, (list, tuple)):
            for y in x:
                rec(y)
        elif x is not None:
            out.append(x)
    rec(v)
    return np.asarray(out, dtype=np.float64)


# --------------------------------------------------------------------------
# range image -> Cartesian
# --------------------------------------------------------------------------

def _transform_from_flat(flat) -> np.ndarray:
    return np.asarray(flat, dtype=np.float64).reshape(4, 4)


def range_image_to_points(range_image: np.ndarray, extrinsic: np.ndarray,
                          inclinations: np.ndarray,
                          pixel_pose: np.ndarray | None = None,
                          frame_pose: np.ndarray | None = None,
                          keep_nlz: bool = False):
    """Unproject one range image to vehicle-frame Cartesian points.

    ``range_image``: ``(H, W, C)`` with channel 0 = range (metres), 1 =
    intensity, 2 = elongation, 3 = in-no-label-zone flag.
    ``inclinations``: ``(H,)`` beam inclinations, ascending (bottom-to-top).
    ``pixel_pose``/``frame_pose``: top-laser rolling-shutter compensation.

    Only *valid* pixels are ever evaluated.  A top-laser range image is
    64x2650 and typically well under half of it carries a return, so masking
    first and then working on the flat survivors avoids computing trig and
    (much more expensively) per-pixel rotation matrices for pixels that are
    about to be discarded.

    Returns ``(points (m,3), intensity (m,), mask (H,W))``.
    """
    H, W = range_image.shape[0], range_image.shape[1]
    rng = range_image[..., 0]
    valid = rng > 0
    if not keep_nlz and range_image.shape[-1] > 3:
        valid &= range_image[..., 3] <= 0        # drop no-label-zone returns
    use_pose = (pixel_pose is not None and frame_pose is not None
                and pixel_pose.shape[:2] == (H, W))
    if use_pose:
        valid &= np.any(pixel_pose != 0, axis=-1)   # pixels without a pose
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return (np.zeros((0, 3), np.float32), np.zeros((0,), np.float32), valid)

    r = rng[rows, cols].astype(np.float64)
    # row 0 of the range image is the TOP beam, so inclinations (given
    # ascending) must be reversed to match row order.
    incl = inclinations[::-1][rows]
    # azimuth decreases with column index; the extrinsic yaw is pre-subtracted
    # here because the full extrinsic rotation is applied afterwards.
    az_correction = math.atan2(extrinsic[1, 0], extrinsic[0, 0])
    azimuth = ((W - 0.5 - cols) / W * 2.0 - 1.0) * np.pi - az_correction

    cos_i, sin_i = np.cos(incl), np.sin(incl)
    pts = np.empty((rows.size, 3), dtype=np.float64)
    pts[:, 0] = r * cos_i * np.cos(azimuth)
    pts[:, 1] = r * cos_i * np.sin(azimuth)
    pts[:, 2] = r * sin_i

    pts = pts @ extrinsic[:3, :3].T + extrinsic[:3, 3]

    if use_pose:
        pp = pixel_pose[rows, cols]                       # (m, 6)
        roll, pitch, yaw = pp[:, 0], pp[:, 1], pp[:, 2]
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        # Z(yaw) Y(pitch) X(roll), applied without materialising (H,W,3,3)
        out = np.empty_like(pts)
        px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
        out[:, 0] = (cy * cp) * px + (cy * sp * sr - sy * cr) * py + (cy * sp * cr + sy * sr) * pz
        out[:, 1] = (sy * cp) * px + (sy * sp * sr + cy * cr) * py + (sy * sp * cr - cy * sr) * pz
        out[:, 2] = (-sp) * px + (cp * sr) * py + (cp * cr) * pz
        out += pp[:, 3:6]                                  # -> world
        inv = np.linalg.inv(frame_pose)                    # world -> vehicle
        pts = out @ inv[:3, :3].T + inv[:3, 3]

    return (pts.astype(np.float32),
            range_image[..., 1][rows, cols].astype(np.float32), valid)


# --------------------------------------------------------------------------
# per-segment extraction
# --------------------------------------------------------------------------

def _calibration(path) -> dict:
    t = _read(path)
    laser = np.asarray(_col(t, "key.laser_name").to_pylist())
    out = {}
    for i, ln in enumerate(laser):
        ext = _transform_from_flat(_nested_values(_col(t, "extrinsic.transform")[i]))
        vals = _nested_values(_col(t, "beam_inclination.values")[i])
        if vals.size == 0:
            lo = float(_nested_values(_col(t, "beam_inclination.min")[i])[0])
            hi = float(_nested_values(_col(t, "beam_inclination.max")[i])[0])
            vals = None
            out[int(ln)] = {"extrinsic": ext, "inclination_range": (lo, hi),
                            "inclinations": None}
        else:
            out[int(ln)] = {"extrinsic": ext, "inclinations": vals,
                            "inclination_range": None}
    return out


def _vehicle_poses(path) -> dict:
    t = _read(path)
    ts = np.asarray(_col(t, "key.frame_timestamp_micros").to_pylist())
    col = _col(t, "world_from_vehicle.transform")
    return {int(ts[i]): _transform_from_flat(_nested_values(col[i]))
            for i in range(len(ts))}


def _boxes(path):
    """Per-frame 3D boxes keyed by timestamp."""
    t = _read(path)
    ts = np.asarray(_col(t, "key.frame_timestamp_micros").to_pylist())
    tid = np.asarray(_col(t, "key.laser_object_id").to_pylist())
    cx = np.asarray(_col(t, "box.center.x").to_pylist(), dtype=np.float64)
    cy = np.asarray(_col(t, "box.center.y").to_pylist(), dtype=np.float64)
    cz = np.asarray(_col(t, "box.center.z").to_pylist(), dtype=np.float64)
    sx = np.asarray(_col(t, "box.size.x").to_pylist(), dtype=np.float64)
    sy = np.asarray(_col(t, "box.size.y").to_pylist(), dtype=np.float64)
    sz = np.asarray(_col(t, "box.size.z").to_pylist(), dtype=np.float64)
    hd = np.asarray(_col(t, "box.heading").to_pylist(), dtype=np.float64)
    typ = np.asarray(_col(t, "].type").to_pylist())
    try:
        npts = np.asarray(_col(t, "num_lidar_points_in_box").to_pylist())
    except KeyError:
        npts = np.full(len(ts), -1)
    try:
        ntop = np.asarray(_col(t, "num_top_lidar_points_in_box").to_pylist())
    except KeyError:
        ntop = np.full(len(ts), -1)
    frames = {}
    for i in range(len(ts)):
        frames.setdefault(int(ts[i]), []).append({
            "track_id": str(tid[i]),
            "center": np.array([cx[i], cy[i], cz[i]]),
            "size": np.array([sx[i], sy[i], sz[i]]),
            "heading": float(hd[i]),
            "type": int(typ[i]) if typ[i] is not None else 0,
            "num_lidar_points_in_box": int(npts[i]) if npts[i] is not None else -1,
            "num_top_lidar_points_in_box": int(ntop[i]) if ntop[i] is not None else -1,
        })
    return frames


def _lidar_frames(path, laser=LASER_TOP):
    """Range images for one laser, keyed by timestamp: ``(H,W,C)`` per return."""
    t = _read(path, columns=["key.laser_name", "key.frame_timestamp_micros",
                             "range_image_return1.values", "range_image_return1.shape",
                             "range_image_return2.values", "range_image_return2.shape"],
              laser=laser)
    ln = np.asarray(_col(t, "key.laser_name").to_pylist())
    ts = np.asarray(_col(t, "key.frame_timestamp_micros").to_pylist())
    out = {}
    for name in ("range_image_return1", "range_image_return2"):
        try:
            vals = _col(t, f"{name}.values")
            shp = _col(t, f"{name}.shape")
        except KeyError:
            continue
        for i in range(len(ts)):
            if int(ln[i]) != laser:
                continue
            shape = np.asarray(_nested_values(shp[i]), dtype=int)
            if shape.size < 3:
                continue
            v = _nested_values(vals[i])
            if v.size != int(np.prod(shape)):
                continue
            out.setdefault(int(ts[i]), []).append(
                v.reshape(tuple(shape)).astype(np.float32))
    return out


def _lidar_pixel_pose(path, laser=LASER_TOP):
    t = _read(path, columns=["key.laser_name", "key.frame_timestamp_micros",
                             "range_image_return1.values",
                             "range_image_return1.shape"], laser=laser)
    ln = np.asarray(_col(t, "key.laser_name").to_pylist())
    ts = np.asarray(_col(t, "key.frame_timestamp_micros").to_pylist())
    vals = _col(t, "range_image_return1.values")
    shp = _col(t, "range_image_return1.shape")
    out = {}
    for i in range(len(ts)):
        if int(ln[i]) != laser:
            continue
        shape = np.asarray(_nested_values(shp[i]), dtype=int)
        v = _nested_values(vals[i])
        if shape.size < 3 or v.size != int(np.prod(shape)):
            continue
        out[int(ts[i])] = v.reshape(tuple(shape)).astype(np.float64)
    return out


def points_in_box(points: np.ndarray, center, size, heading,
                  margin: float = 0.0):
    """Boolean mask of points inside an oriented 3D box, plus the box-local
    coordinates of those points.

    Box-local coordinates are what the analysis needs: the crop is expressed
    with the box centre at the origin and, when ``heading`` is removed, in a
    gravity-aligned frame whose only residual nuisance is yaw.
    """
    center = np.asarray(center, dtype=np.float32)
    half = np.asarray(size, dtype=np.float32) / 2.0 + margin
    # Coarse axis-aligned prefilter first: a frame's cloud has ~10^5 points and
    # a segment has tens of boxes per frame, so rotating the whole cloud once
    # per box dominates extraction cost.
    #
    # The bound must be the xy DIAGONAL, not max(half).  The heading rotation is
    # about z, so it preserves the xy radius: an interior point can therefore
    # have |dx| up to sqrt(half_x^2 + half_y^2), which exceeds max(half).  Using
    # max(half) silently clipped the extremal points along the box's long axis
    # -- precisely the points that dominate lambda_1 -- and so biased s_yaw
    # downward.  z is untouched by the rotation, so half_z is exact there.
    d = points - center
    r_xy = float(np.hypot(half[0], half[1]))
    coarse = (np.abs(d[:, 0]) <= r_xy) & (np.abs(d[:, 1]) <= r_xy) & \
             (np.abs(d[:, 2]) <= half[2])
    mask = np.zeros(points.shape[0], dtype=bool)
    local = np.zeros_like(d)
    if not coarse.any():
        return mask, local
    c, s = math.cos(-heading), math.sin(-heading)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    sub = d[coarse] @ Rz.T
    local[coarse] = sub
    fine = np.all(np.abs(sub) <= half, axis=-1)
    idx = np.flatnonzero(coarse)[fine]
    mask[idx] = True
    return mask, local


def extract_segment(paths: dict, *, laser=LASER_TOP, types=(TYPE_VEHICLE,),
                    min_points: int = 5, ego_motion_compensation: bool = True,
                    keep_heading: bool = False, max_frames=None):
    """Extract per-object point crops for one segment.

    Returns ``(observations, diagnostics)``.  Crops are in the box-local,
    gravity-aligned frame; when ``keep_heading`` is False the annotated heading
    is removed so the residual nuisance is exactly yaw about the vertical axis
    -- but the annotated heading is always recorded in ``yaw_gt`` so nothing is
    lost, and no canonicalization method is ever given it.
    """
    calib = _calibration(paths["lidar_calibration"])
    poses = _vehicle_poses(paths["vehicle_pose"])
    boxes = _boxes(paths["lidar_box"])
    rimgs = _lidar_frames(paths["lidar"], laser=laser)
    ppose = (_lidar_pixel_pose(paths["lidar_pose"], laser=laser)
             if ego_motion_compensation and laser == LASER_TOP
             and "lidar_pose" in paths else {})

    cal = calib.get(laser)
    if cal is None:
        raise RuntimeError(f"no calibration for laser {laser}")
    segment_id = os.path.basename(paths["lidar"])[:-len(".parquet")]

    timestamps = sorted(set(rimgs) & set(boxes))
    if max_frames:
        timestamps = timestamps[:max_frames]

    obs, diag = [], {"n_frames": 0, "n_boxes": 0, "n_kept": 0,
                     "count_ratio": [], "segment": segment_id,
                     "laser": LASER_NAMES.get(laser, str(laser)),
                     "ego_motion_compensation": bool(ppose)}

    for time_index, ts in enumerate(timestamps):
        returns = rimgs[ts]
        H = returns[0].shape[0]
        incl = (cal["inclinations"] if cal["inclinations"] is not None
                else np.linspace(cal["inclination_range"][0],
                                 cal["inclination_range"][1], H))
        pts_all = []
        for ri in returns:
            pp = ppose.get(ts) if ppose else None
            fp = poses.get(ts)
            p, _, _ = range_image_to_points(
                ri, cal["extrinsic"], np.asarray(incl, dtype=np.float64),
                pixel_pose=pp, frame_pose=fp)
            if p.size:
                pts_all.append(p)
        if not pts_all:
            continue
        cloud = np.concatenate(pts_all, axis=0)
        diag["n_frames"] += 1

        for b in boxes[ts]:
            diag["n_boxes"] += 1
            if types and b["type"] not in types:
                continue
            mask, local = points_in_box(cloud, b["center"], b["size"],
                                        b["heading"] if not keep_heading else 0.0)
            n = int(mask.sum())
            ref = (b["num_top_lidar_points_in_box"] if laser == LASER_TOP
                   else b["num_lidar_points_in_box"])
            if ref and ref > 0:
                diag["count_ratio"].append(n / ref)
            if n < min_points:
                continue
            crop = local[mask]
            rng_m = float(np.linalg.norm(b["center"][:2]))
            obs.append(ObjectObservation(
                example_id=f"{segment_id}|{ts}|{b['track_id']}",
                track_id=b["track_id"], log_id=segment_id, time_index=time_index,
                timestamp=int(ts), points=crop.astype(np.float32), n_points=n,
                range_m=rng_m,
                box_dims=(float(b["size"][0]), float(b["size"][1]), float(b["size"][2])),
                yaw_gt=float(b["heading"]),
                category=TYPE_NAMES.get(b["type"], str(b["type"])),
                num_lidar_points_in_box=int(b["num_lidar_points_in_box"]),
                extra={"num_top_lidar_points_in_box":
                       int(b["num_top_lidar_points_in_box"]),
                       "box_center_z": float(b["center"][2])},
            ))
            diag["n_kept"] += 1
    if diag["count_ratio"]:
        cr = np.asarray(diag["count_ratio"])
        diag["count_ratio_median"] = float(np.median(cr))
        diag["count_ratio_p10"] = float(np.quantile(cr, 0.1))
        diag["count_ratio_p90"] = float(np.quantile(cr, 0.9))
    diag.pop("count_ratio")
    return obs, diag


def verify_extraction(paths: dict, laser=LASER_TOP, max_frames=12,
                      tolerance=0.15) -> dict:
    """Validate the range-image unprojection against Waymo's own point counts.

    For every annotated box we compare the number of points our conversion places
    inside it with the dataset's ``num_top_lidar_points_in_box``.  A median ratio
    near 1.0 simultaneously confirms beam-inclination ordering, azimuth
    direction, extrinsic application, ego-motion compensation and box
    containment -- any one of those being wrong scatters points and drives the
    ratio away from 1.

    This is a hard gate: the plan forbids reporting numbers that rest on an
    unvalidated pipeline, so cache building refuses to run until it passes.
    """
    _, diag = extract_segment(paths, laser=laser, types=(), min_points=0,
                             max_frames=max_frames)
    med = diag.get("count_ratio_median", float("nan"))
    ok = bool(np.isfinite(med) and abs(med - 1.0) <= tolerance)
    return {"passed": ok, "median_count_ratio": med,
            "p10": diag.get("count_ratio_p10"), "p90": diag.get("count_ratio_p90"),
            "n_boxes": diag["n_boxes"], "n_frames": diag["n_frames"],
            "ego_motion_compensation": diag["ego_motion_compensation"],
            "tolerance": tolerance,
            "interpretation": (
                "pass" if ok else
                "FAIL: unprojection disagrees with the dataset's own per-box "
                "point counts; do not use this cache for science until fixed")}


def _process_one(job):
    """Download -> extract -> cache one segment.  Module level so it pickles."""
    (seg, split, root, types, min_points, laser, keep_parquet, cache_dir,
     dataset, version) = job
    try:
        paths = download_segment(seg, split=split, root=root)
        obs, diag = extract_segment(paths, laser=laser, types=types,
                                    min_points=min_points)
        store = SequentialLidarObjects(cache_dir, dataset, version, split)
        n = store.write_log(seg, obs)
        if not keep_parquet:
            for pth in paths.values():
                try:
                    os.remove(pth)
                except OSError:
                    pass
        return {"segment": seg, "n": n, "diag": diag, "error": None}
    except Exception as e:                       # keep the sweep going
        return {"segment": seg, "n": 0, "diag": None, "error": repr(e)[:400]}


def build_cache(split="validation", n_segments=None, root=DATA_ROOT,
                types=(TYPE_VEHICLE,), min_points=5, laser=LASER_TOP,
                keep_parquet=False, verify_first=True, verbose=True,
                workers=8):
    """Download segments, extract object crops, and cache them.

    Segments are independent, so extraction runs across a process pool
    (unprojection is CPU-bound numpy).  Parquet files are deleted after
    extraction unless ``keep_parquet``: the raw components are ~150 MB per
    segment while the crops are a few MB, and the crops are what every phase
    actually consumes.

    Failures are recorded per segment rather than aborting the sweep, and the
    count of failed segments is reported so a partial cache is never mistaken
    for a complete one.
    """
    acc = check_access(split)
    if not acc["ok"]:
        raise RuntimeError(f"Waymo access check failed.\n{acc['hint']}\n"
                           f"stderr: {acc['stderr_head']}")
    segments = list_segments(split)
    if n_segments:
        segments = segments[:n_segments]
    cache_dir = os.path.join(root, "cache", f"waymo-{WAYMO_VERSION}-{split}-"
                             f"{'-'.join(TYPE_NAMES.get(t, str(t)).lower() for t in types) or 'all'}")
    store = SequentialLidarObjects(cache_dir, "waymo", WAYMO_VERSION, split)
    os.makedirs(cache_dir, exist_ok=True)
    done = set(store.logs())
    todo = [s for s in segments if s not in done]
    diags, errors = [], []

    # Hard gate: the unprojection must agree with Waymo's own per-box point
    # counts before any of it is cached for science (plan §27 Numerics).
    verified = None
    check_path = os.path.join(cache_dir, f"extraction_check_{split}.json")
    if os.path.exists(check_path):
        with open(check_path) as f:
            verified = json.load(f)
    if verify_first and verified is None and todo:
        paths = download_segment(todo[0], split=split, root=root)
        verified = verify_extraction(paths, laser=laser)
        if verbose:
            print(f"[waymo] extraction check: {verified}", flush=True)
        if not verified["passed"]:
            raise RuntimeError(
                f"range-image unprojection failed validation: {verified}")
        with open(check_path, "w") as f:
            json.dump(verified, f, indent=2)

    jobs = [(seg, split, root, types, min_points, laser, keep_parquet,
             cache_dir, "waymo", WAYMO_VERSION) for seg in todo]
    if workers and workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_process_one, j): j[0] for j in jobs}
            for i, fut in enumerate(as_completed(futs)):
                r = fut.result()
                if r["error"]:
                    errors.append({"segment": r["segment"], "error": r["error"]})
                else:
                    diags.append(r["diag"])
                if verbose:
                    cr = (r["diag"] or {}).get("count_ratio_median", float("nan"))
                    print(f"[waymo] {i+1}/{len(jobs)} {r['segment']}: "
                          f"{r['n']} obs (ratio {cr:.2f})"
                          f"{' ERROR ' + r['error'] if r['error'] else ''}",
                          flush=True)
    else:
        for i, j in enumerate(jobs):
            r = _process_one(j)
            (errors if r["error"] else diags).append(
                {"segment": r["segment"], "error": r["error"]} if r["error"] else r["diag"])
            if verbose:
                print(f"[waymo] {i+1}/{len(jobs)} {r['segment']}: {r['n']} obs",
                      flush=True)

    idx = store.build_index(force=True)
    ratios = [d["count_ratio_median"] for d in diags
              if d and "count_ratio_median" in d]
    meta = {"verification": verified, "n_segments_requested": len(segments),
            "n_segments_processed": len(diags), "n_segments_failed": len(errors),
            "errors": errors[:50],
            "count_ratio_across_segments": {
                "median": float(np.median(ratios)) if ratios else None,
                "min": float(np.min(ratios)) if ratios else None,
                "max": float(np.max(ratios)) if ratios else None,
                "n": len(ratios)},
            "diagnostics": diags[:50], "index_summary":
            {k: v for k, v in idx.items() if k != "observations"}}
    with open(os.path.join(cache_dir, "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return store, meta
