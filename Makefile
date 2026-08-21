.PHONY: setup test benchmark phase0 phase1 phase2 phase6 clean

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
