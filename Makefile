.PHONY: setup test benchmark phase0 phase1 phase2 phase6 clean \
        iclr-data iclr-realdata iclr-figures iclr-tables iclr-all \
        waymo-cache waymo-a1 waymo-a2 waymo-a3 spice-b4 spice-b1

VENV=.venv/bin
PY=$(VENV)/python

setup:
	uv venv .venv
	uv pip install -r requirements.txt

test:
	$(PY) -m pytest -q

# Offline benchmark suite (no downloads): phases 0,1,2,4,6 + improvement experiments
benchmark: phase0 phase1 phase2 phase4 phase6 h5 h1 scaling frontiers downstream

# Everything, including the auto-downloaded real datasets (phases 3, 5)
all-phases: benchmark phase3 phase5

h5:
	$(PY) -m stabench.run h5

h1:
	$(PY) -m stabench.run h1

frontiers:
	$(PY) -m stabench.run frontiers

scaling:
	$(PY) -m stabench.run scaling

downstream:
	$(PY) -m stabench.run downstream

phase0:
	$(PY) -m stabench.run phase0

phase1:
	$(PY) -m stabench.run phase1-all

phase2:
	$(PY) -m stabench.run phase2

phase4:
	$(PY) -m stabench.run phase4

phase6:
	$(PY) -m stabench.run phase6

# Real datasets (auto-downloaded on first run)
phase3:
	$(PY) -m stabench.run prepare --dataset modelnet40
	$(PY) -m stabench.run phase3

phase5:
	$(PY) -m stabench.run prepare --dataset md17 --molecule aspirin
	$(PY) -m stabench.run phase5 --molecule aspirin

clean:
	rm -rf runs .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +


# ---------------------------------------------------------------------------
# ICLR real-data experiments (see docs/iclr_experiment_plan.md)
# ---------------------------------------------------------------------------
# Waymo needs a one-time licence acceptance at https://waymo.com/open/ plus
#   gcloud auth login
# SPICE 2.0.1 is a 37.5 GB public download from Zenodo record 10975225.

SPICE_HDF5=data/spice/SPICE-2.0.1.hdf5
WAYMO_SEGMENTS?=60
WAYMO_WORKERS?=12

$(SPICE_HDF5):
	mkdir -p data/spice
	curl -L --retry 5 -C - -o $(SPICE_HDF5) \
	  "https://zenodo.org/api/records/10975225/files/SPICE-2.0.1.hdf5/content"

# Download + index SPICE, and build the Waymo object-crop cache.  The Waymo
# step refuses to proceed unless the range-image unprojection agrees with the
# dataset's own per-box point counts.
iclr-data: $(SPICE_HDF5)
	$(PY) -m stabench.run prepare --dataset spice
	$(PY) -m stabench.run prepare --dataset md17 --molecule aspirin
	$(PY) -m stabench.run waymo-check
	$(PY) -m stabench.run waymo-cache --segments $(WAYMO_SEGMENTS) --workers $(WAYMO_WORKERS)

waymo-cache:
	$(PY) -m stabench.run waymo-cache --segments $(WAYMO_SEGMENTS) --workers $(WAYMO_WORKERS)

# Priority order follows the plan (§29): Waymo A1-A4, then SPICE B4/B1-B3.
waymo-a1:
	$(PY) -m stabench.run waymo-population
waymo-a2:
	$(PY) -m stabench.run waymo-sensitivity
waymo-a3:
	$(PY) -m stabench.run waymo-temporal
spice-b4:
	$(PY) -m stabench.run spice-population
spice-b1:
	$(PY) -m stabench.run spice-energy-force

iclr-realdata: waymo-a1 waymo-a2 waymo-a3 spice-b4 spice-b1

# Both regenerate every paper artifact from stored per-example results; no
# model is re-run, so a plotting change costs seconds rather than GPU hours.
iclr-figures:
	$(PY) -m stabench.run artifacts
iclr-tables: iclr-figures

iclr-all: iclr-data iclr-realdata iclr-figures
