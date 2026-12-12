#!/usr/bin/env bash
# Clean-install reproduction of the openplasmofluid 0.7.0 benchmark results.
#
#   bash scripts/reproduce.sh [smoke|full] [WORKERS]
#
#   smoke  ~1 h on 4 cores: tiny shards, every stage and grid, checks that the pipeline runs end to end
#   full   the paper: ~100,000 designs per family, all grids (several days on a 20-core workstation;
#          the stages are resumable, so the script can be re-run after an interruption)
set -euo pipefail
MODE=${1:-smoke}
WORKERS=${2:-$(nproc)}
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"

# 1. fresh virtual environment with the pinned versions
python3 -m venv .venv-repro
source .venv-repro/bin/activate
pip install --upgrade pip
pip install -r requirements-lock.txt
pip install -e .
python -c "import openplasmofluid as o; print('openplasmofluid', o.__version__, 'physics revision', o.PHYSICS_REVISION)"

# 2. unit tests
python -m pytest -q tests

# 3. experiments
if [ "$MODE" = "smoke" ]; then
  CFG=experiments/configs/benchmark_smoke.yaml
else
  CFG=experiments/configs/benchmark.yaml
fi
sed -i "s/^workers: .*/workers: $WORKERS/" "$CFG"
python -m experiments.run --config "$CFG"                 # data, tasks, stats, validation, runs, tuning,
                                                          # tuned runs, OOD, verification, manifest
# 4. tables, figures and machine-readable results
OUT=$(python - <<PY
import yaml; print(yaml.safe_load(open("$CFG"))["out"])
PY
)
python -m experiments.report --config "$CFG" --out "$OUT/paper" --npj
echo "done: results in $OUT, paper tables/figures/data in $OUT/paper"
echo "manifest: $OUT/manifest.json"
