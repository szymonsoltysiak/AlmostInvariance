"""Stage C1 step 2: validation-only threshold calibration, locked before any test use.

Scores are the model-free polynomial orientation scores, so the thresholds are
shared by every seed and every checkpoint.  Writes
manuscript_v2/logs/pcam_thresholds.json (with a content hash) -- every later
stage reads thresholds from that file only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mafw  # noqa: E402
import pcam_data  # noqa: E402

BUDGETS = (1.02, 1.05, 1.15, 1.35, 1.75, 2.50)
PRIMARY = 1.35


def main():
    _, m = pcam_data.load("val")
    s = torch.from_numpy(m["scores"]).double()
    out = {"split": "val (8,000 balanced PCam valid patches)", "budgets": list(BUDGETS),
           "primary_budget": PRIMARY, "C_PCam": mafw.C_PCAM, "sparsemax": {}, "smooth": {},
           "support_histogram_val": {}}
    for kind in ("sparsemax", "smooth"):
        for b in BUDGETS:
            c = mafw.calibrate_threshold(kind, s, b)
            out[kind][str(b)] = c
            w = mafw.weights_for(kind, s, c["t"])
            k = mafw.n_eval(w)
            out["support_histogram_val"][f"{kind}@{b}"] = [float((k == j).double().mean())
                                                         for j in (1, 2, 3, 4)]
            print(kind, b, c, flush=True)
    t_p = out["sparsemax"][str(PRIMARY)]["t"]
    out["softmax_tau"] = {"tau": t_p, "rule": "temperature = sparsemax threshold at the "
                                              "primary budget E_val[N]=1.35"}
    out["zero_fade_t"] = {"t": t_p / 2.0, "rule": "zero-fade collar {g < 2 t_zf} coincides with "
                                                  "the sparsemax two-branch region {g < t} at "
                                                  "the primary budget"}
    out["random_allocation_p"] = {str(b): (b - 1.0) / 3.0 for b in BUDGETS}
    blob = json.dumps(out, sort_keys=True).encode()
    out["content_sha256"] = hashlib.sha256(blob).hexdigest()
    out["git_sha"] = mafw.git_sha()
    mafw.dump_json(out, os.path.join(mafw.LOG_DIR, "pcam_thresholds.json"))


def load():
    return json.load(open(os.path.join(mafw.LOG_DIR, "pcam_thresholds.json")))


if __name__ == "__main__":
    main()
