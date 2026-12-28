"""Warm, CUDA-event-synchronised latency of the three execution strategies.

The GPU on this machine is shared with an unrelated job running at ~100%
utilisation, so absolute latencies are inflated and noisy; we therefore report
medians and IQRs over many repetitions, interleave strategies within each
repetition (so contention affects them alike), and log nvidia-smi utilisation.
"""
from __future__ import annotations

import numpy as np
import torch

import mafw

BATCHES = (1, 8, 32, 128, 256)


@torch.no_grad()
def profile(encoder, x_pool: torch.Tensor, w_pool: torch.Tensor, batches=BATCHES,
            reps=30, warmup=5, strategies=("dense", "dynamic", "bucketed"), seed=0):
    """x_pool: (N,C,H,W) on device; w_pool: (N,4) weights. Returns per-(B,strategy) stats.

    Every repetition draws a fresh random batch of B samples from the pool (so the
    support-size mix is the realistic one for that operating point) and times the
    full weighted forward including orbit construction.
    """
    encoder.eval()
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for B in batches:
        times = {s: [] for s in strategies}
        for r in range(warmup + reps):
            idx = torch.randint(0, x_pool.shape[0], (B,), generator=gen).to(x_pool.device)
            xb, wb = x_pool[idx], w_pool[idx]
            for s in strategies:
                fn = mafw.STRATEGIES[s]
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                st.record()
                fn(encoder, mafw.c4_orbit(xb), wb)
                en.record()
                torch.cuda.synchronize()
                if r >= warmup:
                    times[s].append(st.elapsed_time(en))
        for s in strategies:
            a = np.array(times[s])
            out[f"B={B}/{s}"] = {"median_ms": float(np.median(a)),
                                 "p25_ms": float(np.quantile(a, 0.25)),
                                 "p75_ms": float(np.quantile(a, 0.75)),
                                 "per_sample_median_ms": float(np.median(a)) / B,
                                 "reps": int(a.size)}
    out["mean_n_eval_pool"] = float(mafw.n_eval(w_pool).float().mean())
    out["gpu_state"] = mafw.hardware_info().get("nvidia_smi")
    return out
