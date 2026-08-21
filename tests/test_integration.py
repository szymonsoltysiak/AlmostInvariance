"""Integration test: a small train -> save -> reload -> evaluate -> report cycle,
and the reproducibility rule that a checkpoint reproduces its evaluation."""
import os

import torch
import torch.nn as nn

from stabench.groups import SO3
from stabench.datasets import so3_cloud
from stabench.methods import LearnedRelaxedMatrix
from stabench.methods.base import as_canonical_fn
from stabench.eval import evaluate_method, strip_tensors
from stabench.metrics import invariance_defect


class TinyFrameNet(nn.Module):
    """Minimal permutation-invariant net: max-pool features -> 3x3 matrix."""
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 64))
        self.head = nn.Linear(64, 9)

    def forward(self, x):                      # x: (B, N, 3)
        h = self.enc(x).max(dim=1).values      # (B, 64)
        return self.head(h).view(-1, 3, 3)


def _train_one(net, group, steps=30, device="cpu"):
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    gen = torch.Generator(device=device).manual_seed(1)
    for _ in range(steps):
        x, params = so3_cloud(16, 64, eig_gap=0.4, orient=1.0, device=device, generator=gen)
        R = params["gt_rotation"]
        target = torch.bmm(x, R)               # de-rotate target
        pred = net(x)
        canon = torch.bmm(x, pred.transpose(1, 2))
        loss = ((canon - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def test_train_save_reload_evaluate_report(tmp_path):
    device = "cpu"
    group = SO3()
    net = _train_one(TinyFrameNet().to(device), group, steps=20, device=device)

    ckpt = os.path.join(tmp_path, "tiny.pth")
    torch.save(net.state_dict(), ckpt)

    x, _ = so3_cloud(8, 64, eig_gap=0.4, orient=1.0)
    method = LearnedRelaxedMatrix(net, group)
    # identically-seeded generators so the random invariance/sensitivity draws
    # match; any difference then reflects the checkpoint, not sampling noise.
    res_before = evaluate_method(method, group, x, do_jacobian=False,
                                 do_adversarial=False,
                                 generator=torch.Generator().manual_seed(7))

    # reload into a fresh model
    net2 = TinyFrameNet().to(device)
    net2.load_state_dict(torch.load(ckpt, map_location=device))
    net2.eval()
    method2 = LearnedRelaxedMatrix(net2, group)
    res_after = evaluate_method(method2, group, x, do_jacobian=False,
                                do_adversarial=False,
                                generator=torch.Generator().manual_seed(7))

    # checkpoint reproduces its evaluation after reload
    assert abs(res_before["invariance_defect"]["mean"]
               - res_after["invariance_defect"]["mean"]) < 1e-5
    assert abs(res_before["orbit_defect"]["mean"]
               - res_after["orbit_defect"]["mean"]) < 1e-5

    # report/JSON is serialisable
    import json
    js = json.dumps(strip_tensors(res_after))
    assert "invariance_defect" in js


def test_phase1_smoke_end_to_end(tmp_path):
    from stabench.experiments import phase1_synthetic
    out = phase1_synthetic.run("SO2", seed=0, device="cpu",
                               out_root=str(tmp_path), quick=True)
    assert os.path.exists(os.path.join(out, "REPORT.md"))
    assert os.path.exists(os.path.join(out, "manifest.json"))
    assert os.path.exists(os.path.join(out, "summary.json"))
    # manifest records git + env + seed
    import json
    man = json.load(open(os.path.join(out, "manifest.json")))
    assert man["seed"] == 0
    assert "git" in man and "env" in man
