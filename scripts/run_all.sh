#!/usr/bin/env bash
# Full stabench benchmark suite. Run from the repo root with the venv active:
#   source .venv/bin/activate && bash scripts/run_all.sh
# Offline phases (0,1,2,6) need no downloads; phase 3 downloads ModelNet40 (~435MB).
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "== tests =="
python -m pytest -q

echo "== phase 0: audit =="
python -m stabench.run phase0

echo "== phase 1: synthetic Pareto (SO2, SO3, C3, S6) =="
python -m stabench.run phase1-all         # ~5-8 min on a modern GPU

echo "== phase 2: loops & holonomy =="
python -m stabench.run phase2

echo "== phase 4: symmetry-aware pose ambiguity (synthetic solids) =="
python -m stabench.run phase4

echo "== phase 6: temporal =="
python -m stabench.run phase6

echo "== H5: mixture-distribution experiment =="
python -m stabench.run h5

echo "== H1: empirical lower-envelope at fixed sensitivity budget =="
python -m stabench.run h1

echo "== frontiers: within-family curves, Boltzmann temperature, grid resolution =="
python -m stabench.run frontiers

echo "== scaling laws (log-log fits) =="
python -m stabench.run scaling

echo "== downstream consequence =="
python -m stabench.run downstream

echo "== phase 3: ModelNet40 (downloads ~435MB on first run) =="
python -m stabench.run prepare --dataset modelnet40
python -m stabench.run phase3

echo "== phase 5: MD17 aspirin (downloads ~190MB on first run) =="
python -m stabench.run prepare --dataset md17 --molecule aspirin
python -m stabench.run phase5 --molecule aspirin

echo "All done. See runs/<name>-<timestamp>/REPORT.md for each experiment."
