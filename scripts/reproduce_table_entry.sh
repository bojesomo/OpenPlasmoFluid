#!/usr/bin/env bash
# Reproduce two entries of main Table 2 (T1, spheres) from the public archive, without signing in anywhere.
#
#   bash scripts/reproduce_table_entry.sh [workdir]
#
# A. k-NN lookup, run from scratch on the archived F1 training data and T1 task (deterministic):
#    expected best-of-5 MAE 3.53e-3 (Table 2: 3.5) and success 79.8% (Table 2: 80).
# B. Re-scoring of the archived hybrid proposals (seed 0) with the reference model:
#    expected MAE 0.286e-3 (Table 2: 0.3, mean of seeds 0.29) and success 100%.
#
# Needs: this repository (release v0.7.0) installed with  pip install -e ".[all]",  curl, unzip, and about
# 1.5 GB of disk. Downloads data_F1.zip, tasks.zip and runs.zip from Zenodo (doi:10.5281/zenodo.25124583).
# Takes about 15 min on 8 cores (mostly the re-simulation scoring of 2,500 proposals per entry).
set -euo pipefail
WORK=${1:-reproduce_check}
REC=https://zenodo.org/records/25124583/files
mkdir -p "$WORK" && cd "$WORK"
for f in data_F1.zip tasks.zip runs.zip; do
  [ -f "$f" ] || curl -fL --retry 3 -o "$f" "$REC/$f?download=1"
done
unzip -qn data_F1.zip && unzip -qn tasks.zip tasks/F1_T1.npz && unzip -qn runs.zip runs/F1_T1_hybrid_s0.npz
mkdir -p check

echo "== A. k-NN lookup from scratch"
python -m baselines.knn.run --task tasks/F1_T1.npz --train "data/F1/train_*.npz" --M 5 --seed 0 --out check/knn.npz
python -m evaluate.run --task tasks/F1_T1.npz --proposals check/knn.npz --name knn --leaderboard check/knn.json > /dev/null

echo "== B. re-scoring the archived hybrid proposals"
python -m evaluate.run --task tasks/F1_T1.npz --proposals runs/F1_T1_hybrid_s0.npz --name hybrid \
    --leaderboard check/hybrid.json > /dev/null

python - <<'EOF'
import json
exp = {"knn": (3.5286821e-3, 0.798), "hybrid": (2.8584631e-4, 1.0)}
ok = True
for m, (mae, succ) in exp.items():
    r = json.load(open(f"check/{m}.json"))[-1]
    got_mae, got_s = r["resim_MAE_bestM"], r["success_rate@MAE<=0.005"]
    good = abs(got_mae - mae) <= 0.01 * mae and abs(got_s - succ) <= 0.005
    ok &= good
    print(f"{m:7s} MAE {got_mae * 1e3:.3f}e-3 (archived {mae * 1e3:.3f}e-3)  success {100 * got_s:.1f}% "
          f"(archived {100 * succ:.1f}%)  {'OK' if good else 'DIFFERENT'}")
print("reproduced" if ok else "NOT reproduced: see above")
EOF
