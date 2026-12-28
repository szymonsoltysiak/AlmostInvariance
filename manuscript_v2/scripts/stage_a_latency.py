"""Stage A / G2 latency: 3 strategies x B in {1,8,32,128,256} at every PCam operating point.

Latency depends on the architecture and the support-size mix, not on trained
weights, so a fixed-seed eval-mode BN CNN (578,978 params) is used.  Weights are
the locked validation thresholds applied to 8,192 test patches.
Writes manuscript_v2/logs/stage_a_latency.json.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import latency  # noqa: E402
import mafw  # noqa: E402
import pcam_data  # noqa: E402
import stage_c_calibrate  # noqa: E402
from models_v3 import SmallCNNv3  # noqa: E402


def main():
    th = stage_c_calibrate.load()
    x, m = pcam_data.load("test")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(x.shape[0], 8192, replace=False))
    xp = pcam_data.to_float(torch.from_numpy(np.asarray(x[idx])).cuda())
    s = torch.from_numpy(m["scores"][idx]).cuda()
    u = torch.from_numpy(m["u"][idx]).cuda()
    torch.manual_seed(0)
    enc = SmallCNNv3(width=24, norm="bn").cuda().eval()
    points = {"hard": mafw.hard_weights(s), "uniform": mafw.uniform_weights(s),
              "softmax": mafw.softmax_weights(s, th["softmax_tau"]["tau"])}
    for b in th["budgets"]:
        points[f"sparsemax@{b}"] = mafw.sparsemax_weights(s, th["sparsemax"][str(b)]["t"])
        points[f"smooth@{b}"] = mafw.smooth_compact_weights(s, th["smooth"][str(b)]["t"])
        points[f"randalloc@{b}"] = mafw.random_allocation_weights(
            s, u, th["random_allocation_p"][str(b)])
    out = {"note": ("GPU shared with an unrelated job at ~100% utilisation: absolute "
                    "latencies are inflated/noisy; strategies are interleaved per "
                    "repetition so contention affects them alike. The dynamic strategy "
                    "incurs a device->host sync (data-dependent shape) and uses atomic "
                    "index_add_ accumulation; no 'zero-sync' claim is made."),
           "encoder": "SmallCNNv3(width=24, BN, eval), fp32, TF32 default", "points": {}}
    for name, w in points.items():
        print(name, flush=True)
        out["points"][name] = latency.profile(enc, xp, w.float(), reps=40, warmup=8)
    out["meta"] = {"git_sha": mafw.git_sha(), "hardware": mafw.hardware_info()}
    mafw.dump_json(out, os.path.join(mafw.LOG_DIR, "stage_a_latency.json"))


if __name__ == "__main__":
    main()
