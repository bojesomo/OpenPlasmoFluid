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
RECORD=25124583
# the baselines/evaluate/tasks modules live in the repository root, not in the installed package
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORK" && cd "$WORK"
# Download through Zenodo's files API (the /records/.../files/...?download=1 web links can answer 403 to
# scripted clients). Files already present (e.g. downloaded by hand in a browser) are not fetched again.
python - "$RECORD" data_F1.zip tasks.zip runs.zip <<'PY'
import json, os, sys, urllib.request
record, wanted = sys.argv[1], sys.argv[2:]
UA = {"User-Agent": "Mozilla/5.0 (OpenPlasmoFluid reproduce_table_entry.sh)", "Accept": "application/json"}
missing = [f for f in wanted if not os.path.exists(f)]
if not missing:
    sys.exit(0)
try:
    with urllib.request.urlopen(urllib.request.Request(f"https://zenodo.org/api/records/{record}", headers=UA),
                                timeout=60) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
except Exception as e:
    sys.exit(f"Could not read the Zenodo record {record}: {e}\nDownload {', '.join(missing)} by hand from "
             f"https://zenodo.org/records/{record} into {os.getcwd()} and run this script again.")
for name in missing:
    if name not in files:
        sys.exit(f"{name} is not in the record; files there: {', '.join(sorted(files))}")
    url = files[name]["links"].get("content") or files[name]["links"]["self"]
    print(f"downloading {name} ({files[name]['size'] / 1e6:.0f} MB)", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
        with urllib.request.urlopen(req, timeout=600) as r, open(name + ".part", "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        os.replace(name + ".part", name)
    except Exception as e:
        sys.exit(f"Download of {name} failed: {e}\nDownload it by hand from https://zenodo.org/records/{record} "
                 f"into {os.getcwd()} and run this script again.")
PY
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
