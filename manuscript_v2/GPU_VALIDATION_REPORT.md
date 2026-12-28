# GPU validation of margin-adaptive weighted frames (INSTRUCTIONS.md, v3): report

Run date: 2026-12-19/20. The hardware was one NVIDIA GPU (98 GB) shared with another user's long-running training job. That job was left alone the whole time: it was never paused, killed or reprioritised. It held the card at ~100 % utilisation and ~45 GB throughout, which affects the latency numbers (see §A).

All numbers below are read from `manuscript_v2/logs/*.json`. The tables in `manuscript_v2/data/` are regenerated from those logs by `scripts/export_artifacts.py`.

## Gate summary

| Gate | Stage | Status | One-line reason |
|---|---|---|---|
| G0 | A | **PASS** | 517/517 assertions: invariance, ties, exact zeros, A^Δ⊆A^sm, C² derivatives, planar `X M(v)` convention, √2 isometry |
| G1 | B | **BLOCKED** | `manuscript_v2/` (main.tex, sections, `run_stage_b_experiments.py`, `stage_b_verification.json`) does not exist in the repo, its branches or the remote. I created the directory for the outputs only |
| G2 | A | **PASS** | dense / dynamic / bucketed agree < 1e-6 (outputs and gradients); latency logged for 3 strategies × B∈{1,8,32,128,256} × 21 operating points |
| G3 | C1 | **PASS** | thresholds from validation only (hash-locked); 300 operating points; 0 envelope violations; smooth identity exact (max diff 1.1e-16); 0 R_t-bound violations; sparsemax support ⊆ smooth support |
| G4 | C2/C3/D2 | **PASS (procedure)** | 5 seeds per arm, paired diffs vs Hard/Aug/RandAlloc/Uniform with t-CIs (df = 4). Reaching noninferiority is a scientific outcome, not a gate (see below) |
| G5 | E | **PASS (with findings)** | SiLU energy models, Å coordinates, force equivariance error ≤ 3e-12 (fp64) for every invariant arm; the predicted force jumps for sparsemax and continuity for smooth are both observed |
| G6 | export | **PASS** | 40 files regenerate byte-identically on a rerun; `gpu_validation_tables.tex` compiles with tectonic |
| D1 | Waymo | **BLOCKED** | no Waymo Open Dataset credentials or data on this machine |
| F | — | **DEFERRED** | per the instructions (only after 1–8 are locked) |

## Headline scientific findings (including the negative ones)

1. **The pre-registered primary endpoint is NOT met on the from-scratch CNN (Track B-Controlled).** The endpoint is AUROC(Sparsemax-Pred @ E[N]=1.35) − AUROC(Uniform 4-pass, matched updates), with a noninferiority margin of −0.005.
   - Controlled (GroupNorm, 5 seeds): **−0.0038**, 95 % CI [−0.0150, +0.0074], one-sided LCB −0.0124. Inconclusive: the CI is too wide (seed sd 0.009), not a clear loss.
   - Legacy (BatchNorm, frozen statistics after warm-up, 5 seeds): **−0.0141**, CI [−0.0213, −0.0069], LCB −0.0196. Inferior.
   - ConvNeXt-Tiny fine-tune (C3, 5 seeds): **+0.0012**, CI [−0.0026, +0.0050], LCB −0.0017. Noninferior. But Uniform does not beat Hard there (−0.0010 [−0.0075, +0.0055]), so the test has little power to detect any benefit from extra passes.
2. **Margin-adaptive allocation is not distinguishable from random allocation at the same budget.** This is the main negative result. The orbit-hash randomized allocation spends the same E[N] on randomly chosen orbits.
   - C1 frozen (5 seeds): Sparsemax@1.35 − RandAlloc@1.35 = −0.00003 [−0.00025, +0.00018].
   - C2 Controlled: +0.0011 [−0.0116, +0.0138]. At 1.05: −0.0015 [−0.0077, +0.0047]. At 2.5: +0.0012 [−0.0047, +0.0071].
   - C3 fine-tune: +0.0008 [−0.0042, +0.0057].
   - C3 frozen probes: statistically positive but tiny (+0.00016 for the linear probe, +0.00037 for the MLP probe).
   - Reason: the score margin barely predicts where the orbit predictions disagree. Spearman(margin g, D_full) is +0.08…+0.12 for the C1 CNN and −0.05 (linear) / −0.08 (MLP) for the ConvNeXt probes.
3. **What the margin weights do deliver is local stability.** Tie-directed sensitivity S^tie at r = 0.1, low-margin test patches, mean of 5 per-seed maxima:

   | Method | C1 frozen CNN | C2 trained, own rule |
   |---|---|---|
   | hard | 4.71 | 5.86 |
   | sparsemax@1.35 | 0.66 | 1.30 |
   | smooth@1.35 | 0.22 | 0.35 |
   | uniform | 0.012 | 0.02 |
   | randalloc@1.35 | — | 5.24 (its S^random is 4.2) |

   - The randalloc row is a warning, not a recommendation: the hash allocation control is itself discontinuous.
   - Adversarial (PGD) sensitivity is ~2–5 for every method. Backbone sensitivity dominates it, so the frame weighting does not change it.
4. **The compute law holds exactly. Wall-clock savings appear only at large batch on this shared GPU.**
   - E[N] tracked the target on test: 1.335 at 1.35 and 2.53 at 2.5.
   - At B = 256 and E[N] ≈ 1.33: dense 29.5 ms vs dynamic 16.8 ms and bucketed 15.9 ms.
   - At B ≤ 32, dense (one batched pass of 4) is faster: 0.1–1.3 ms vs 5–8 ms. The sparse paths need host syncs, and each sync waits for a time slice of the other job, so the small-B figures are contention-inflated.
5. **Molecules (Stage E): the smoothness predictions hold, but the frame-based models are poor force fields.**
   - G5 force jumps across bisected V4 support transitions (median, eV/Å):
     - Sparsemax: 0.34 (ethanol) and 0.29 (benzene), the same at every step from h = 1e-4 down to 1e-9. These are true discontinuities.
     - Smooth: 3.9e-3 → 3.9e-8 (ethanol) and 7e-4 → 7e-9 (benzene), shrinking linearly with h. These forces are continuous.
   - But every PCA+V4-frame arm learns forces 4–6× worse than the distance-invariant baseline.
     - Test force MAE (meV/Å, 5 seeds), ethanol / benzene: dist 105 / 110, ECSE 569 / 465, hard 658 / 633, sparsemax 685 / 623, smooth 709 / 639. The zero-force predictor scores 875 / 660.
     - **Benzene Raw+aug collapsed to the zero-force solution** (MAE 660 = baseline, predicted |F| ≈ 0).
   - Cause: the eigenframe is not consistent across the data.
     - The V4 sign choice is close to uniform: train histograms [182, 230, 284, 304] for ethanol and [243, 245, 271, 241] for benzene.
     - Canonical coordinates spread 0.72 Å (ethanol) and 0.99 Å (benzene), against an intrinsic Kabsch-aligned spread of 0.19 Å and 0.05 Å.
     - Benzene is a symmetric top, so its in-plane axes are ill-defined.
   - **NVE (fixed 2 ps, Δτ ∈ {0.25, 0.5, 1} fs, 5 seeds × 10 trajectories):**
     - Ethanol: hard explodes in 100 % of trajectories, sparsemax 94–98 %, smooth 62–94 % (fewest at small Δτ), dist / ECSE / Raw+aug ≤ 4 %.
     - Benzene: sparsemax 0–36 % and smooth 0–54 % (both 0 % at 0.25 fs), hard 100 %, ECSE 28–38 %, dist and Raw+aug 0 % (Raw+aug trivially so, since it predicts zero force). Surviving sparsemax and smooth runs still drift 0.17–5 eV, against 1e-4–3e-3 eV for dist.
     - Energy steps that cross a support boundary are much larger than single-frame steps at 0.25 fs (ethanol): sparsemax 0.116 vs 0.003 eV, smooth 0.022 vs 0.007 eV. At 0.25 fs smooth lowers the ethanol explosion rate from 96 % (sparsemax) to 62 %.
     - Because these models are poor force fields, the NVE comparison mixes two effects: frame smoothness and model accuracy. It should be read as a mechanism illustration, not as evidence that the smooth arm is a stable force field.
6. **D2 feasible upper bounds:** the analytic constructions match theory, and since the v3 rerun (2026-12-21) the learned networks track them across the whole Lipschitz range.
   - Analytic constructions:
     - Hopf clip: E = t²/3 to Monte-Carlo precision; slope vs t is 2.00.
     - C2 clip: slope vs a is −1.00, with empirical Lipschitz constant equal to a.
     - Planar direct cubic vector vs attenuated eigenaxis+sign: slopes 1.97 vs 1.00 in t.
   - Learned 1-Lipschitz networks: Björck orthonormalisation + GroupSort, a certified ball projection on the output, and each L warm-started from the previous L. 3000 steps on CUDA.
     - The empirical Lipschitz constant now reaches 0.96–1.0 × L at every L up to 64.
     - SO(2) Hermitian C at L = 8: 0.0057, vs 0.0052 for the Hopf clip at t = 1/8. At L = 64: 4.0e-4.
     - C2 Veronese B at L = 8: 0.0812, vs 0.0795 for the C2 clip at a = 8. At L = 64: 0.0122, vs 0.0099.
     - C2 two-point A at L = 64: 0.0174.
   - Slopes over L ≥ 4 (5 seeds): A −0.82 ± 0.003, B −0.93 ± 0.003, C −1.45 ± 0.02.
     - B approaches the −1 analytic C2 rate.
     - C's slope steepens at small L and flattens towards L = 64, consistent with the t² Hopf law (an L⁻² rate) limited by training.
   - Earlier runs are archived in `runs/v3/archive/`:
     - v1: the SO(2) distance had fp32 cancellation, which added a ~3e-4 floor, and the layers were purely gradient-norm-preserving.
     - v2 (`d2_v2_gain_layers`): gain layers without ball projection. The fits stalled past L ≈ 16, with empirical Lipschitz ≈ 20.

## Per-stage detail

### Stage A (G0, G2)
- `scripts/stage_a_gates.py` → `logs/stage_a_gates.json` (517 checks).
- `scripts/stage_a_latency.py` → `logs/stage_a_latency.json`, table `data/stageA_latency.tex`.

### Stage C1, frozen PCam CNN (G3)
- Backbone: the repo's baseline small CNN with augmentation, retrained for 5 seeds because no checkpoints were in the repo. Test AUROC by seed: 0.878–0.915.
- Test AUROC (mean ± sd over seeds):

  | Method | Test AUROC |
  |---|---|
  | hard | 0.9004 ± 0.0153 |
  | uniform | 0.9030 |
  | softmax | 0.9012 |
  | sparsemax@1.35 | 0.9007 |
  | randalloc@1.35 | 0.9007 |
  | oracle@1.35 | 0.9012 |

- Paired differences for sparsemax@1.35:
  - vs uniform: −0.0024 [−0.0036, −0.0012].
  - vs hard: +0.0003 [+0.0001, +0.0004].
- Full table: `data/pcam_c1_frozen.tex`. Sensitivity: `logs/c1/c1_sensitivity.json`.

### Stage C2, PCam training (G4)
- Controlled track, 21 arms × 5 seeds: Raw 0.9213, Aug 0.9169, Hard 0.9168, Uniform 0.9214, Sparsemax-Pred@1.35 0.9176, Smooth-Pred@1.35 0.9149, RandAlloc@1.35 0.9165, Sparsemax-Pred@2.5 0.9213, Uniform-MC (¼ of the updates) 0.8886, Zero-fade 0.8483, Invariant-2D spectrum net 0.8657.
- Matched-compute comparison: Sparsemax-Pred@1.35 beats Uniform-MC by +0.0291 [+0.0126, +0.0456].
- Legacy track, 4 arms × 5 seeds: Uniform 0.9251, Hard 0.9129, Aug 0.9137, Sparsemax-Pred@1.35 0.9110.
- Outputs: `logs/c2/c2_{controlled,legacy}.json`, the `data/pcam_c2_*` tables, and the primary-endpoint macros in `data/pcam_primary_endpoint_*.tex`.
- Trained-checkpoint sensitivity: `scripts/stage_c2_sensitivity.py` → `data/pcam_panelD_trained.dat`.

### Stage C3, pretrained ConvNeXt-Tiny
- Frozen probes, test AUROC:
  - Linear: hard 0.9284, uniform 0.9378, sparsemax@1.35 0.9296, randalloc 0.9294.
  - MLP: 0.8998 / 0.9125 / 0.9012 / 0.9009.
- Fine-tune, 2000 steps, 5 seeds: Raw 0.9616, Aug 0.9660, Hard 0.9651, Sparsemax-Pred@1.15 0.9635, Sparsemax-Pred@1.35 0.9652, RandAlloc@1.35 0.9645, Uniform 0.9640, Uniform-MC 0.9669.
- Outputs: `logs/c3/c3_probe.json`, `logs/c3/c3_finetune.json`.

### Stage D2
- Outputs: `logs/d2/d2_bounds.json`, the per-run files in `logs/d2/learned/`, and the `data/d2_*` tables.

### Stage E
- Per-molecule outputs: `logs/e/{mol}_calibration.json`, `{mol}_gates.json`, `{mol}_nve.json`, the per-run files in `logs/e/train/`, and the `data/e_*` tables.

## Deviations from the plan (all deliberate and recorded)

1. **Manuscript sources are missing.** Consequences:
   - Stage B / G1 cannot run.
   - `main.tex` cannot be compiled. Only the stand-alone `gpu_validation_tables.tex` wrapper (all exported tables) is compiled.
   - §9 manuscript integration (text edits, `\ref` checks) is not possible. The exported `.tex` / `.dat` files and the macros `\PrimaryDeltaAUROCControlled` etc. are ready to `\input`.
2. **D1 Waymo** was not run (no data or credentials).
3. **Shared GPU.** All latencies were measured under foreign contention. Ratios at large B are meaningful; absolute small-B sparse latencies are inflated.
4. **PCam splits.**
   - Train: the full balanced split (262,144).
   - Validation (calibration only): 8,000 balanced patches from the official valid split.
   - Test: the full official test split (32,754).
   - The test split is the standard public benchmark, so it is not "fresh".
   - Split hashes are in `logs/pcam_splits.json`.
5. **Invariant-2D baseline** uses the orbit-averaged log power spectrum only, without the bispectrum. Its parameter count matches the CNN exactly (578,978).
6. **rMD17** came from the ColabFit Hugging Face mirror, because the figshare download returned 403. Split: 1000 train / 1000 validation / 2000 test, seed 0.
7. **ECSE** is a simplified global frame-ensemble re-implementation, not the published code.
8. **Stage E smooth arm** uses the plan's PCA eigenframe with the C² eigengap blend into the distance net. No attempt was made to "fix" the frame inconsistency, so as not to expand the scope; it is reported as a finding (headline 5).
9. **Tie-reach criterion for S^tie** is projected descent on the score margin, with a 0.002–0.005 reach fraction at r = 0.1. S^tie is therefore a directed lower bound on the sensitivity, not a supremum.
10. **D2 learned fits** (v3) were run on CUDA, 3000 steps at batch 4096, with L warm-starting along each seed (about 1.4 GB VRAM per arm process).

## Reproduction

```bash
cd /home/szymon/repo/AlmostInvariance
S=manuscript_v2/scripts; P=.venv/bin/python
$P $S/stage_a_gates.py && $P $S/stage_a_latency.py                        # G0, G2
$P $S/pcam_data.py && $P $S/stage_c_calibrate.py                          # splits, val-only thresholds
$P $S/stage_c1_frozen.py metrics && $P $S/stage_c1_frozen.py sensitivity  # C1 (needs baseline-track checkpoints from pcam_train.py)
$P $S/pcam_train.py --track controlled --arms <arms> --seeds 0,1,2,3,4    # C2 (see arm list in pcam_train.py)
$P $S/pcam_train.py --track legacy --arms hard,aug,sparsemax_pred@1.35,uniform --seeds 0,1,2,3,4
$P $S/stage_c2_analysis.py occupancy && $P $S/stage_c2_analysis.py c2 && $P $S/stage_c2_sensitivity.py
$P $S/stage_c3_pretrained.py features && $P $S/stage_c3_pretrained.py probe
$P $S/stage_c3_pretrained.py finetune raw,aug,hard,sparsemax_pred@1.15,sparsemax_pred@1.35,randalloc@1.35,uniform,uniform_mc 0,1,2,3,4 2000
$P $S/stage_c2_analysis.py c3
for a in A B C; do D2_DEV=cuda D2_OVERWRITE=1 $P $S/stage_d2_bounds.py learn $a; done; D2_DEV=cuda $P $S/stage_d2_bounds.py
for m in benzene ethanol; do
  $P $S/stage_e_molecules.py train $m dist,hard,sparsemax,smooth,zerofade,raw_aug,ecse 0,1,2,3,4
  $P $S/stage_e_molecules.py gates $m
  $P $S/stage_e_molecules.py reeval $m ecse 0,1,2,3,4      # refresh ECSE frame counts
  $P $S/stage_e_molecules.py nve   $m dist,hard,sparsemax,smooth,zerofade,raw_aug,ecse 0,1,2,3,4
done
$P $S/export_artifacts.py && (cd manuscript_v2 && tectonic -X compile gpu_validation_tables.tex)   # G6
```

Checkpoints and evaluation logits are in `runs/v3/` (not part of `manuscript_v2/`). Run logs are in `runs/v3/logs/`.
