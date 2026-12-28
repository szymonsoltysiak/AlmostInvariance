"""Stage C2 panel D: directed prediction sensitivity of the primary trained arms (r = 0.1).

Same estimators as Stage C1 (S^random, S^tie, S^PGD on 1,000 random + 1,000 low-margin
test patches), applied to the Track B-Controlled checkpoints with each arm's own
inference rule.  Writes manuscript_v2/logs/c1/c2_<arm>_sensitivity.json.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_c1_frozen as C1  # noqa: E402

ARMS = (("hard", "hard"), ("sparsemax_pred@1.35", "sparsemax@1.35"),
        ("smooth_pred@1.35", "smooth@1.35"), ("uniform", "uniform"),
        ("randalloc@1.35", "randalloc@1.35"))

if __name__ == "__main__":
    for arm, rule in ARMS:
        C1.sensitivity(track="controlled", arm=arm, tag=f"c2_{arm.replace('@', '_at_')}",
                       radii=(0.1,), names=[rule], norm="gn")
