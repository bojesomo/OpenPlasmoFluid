"""Build the Zenodo data deposit of a finished benchmark study.

  python scripts/zenodo_pack.py --results results/benchmark --out deposit

Writes into --out (one Zenodo upload each; nothing else is needed):

  data_F1.zip ... data_F4.zip   data/<F>/: train, test, validation and hold-out shards of each family
  tasks.zip                     tasks/: T1, T1N, T1P, T1H, T2X, T2R, T3, T4 task files of every family
  ood.zip                       ood/<split>/: held-out test designs and T1 task of each OOD split
                                (the reduced training shard is not included; tasks.ood rebuilds it from data/)
  runs.zip                      runs/: proposals (*.npz) and per-target scores (*.inst.npz) of every run
  tuning.zip                    tuning/: configurations, validation tasks, runs, leaderboard, best.json
  results.zip                   leaderboard.jsonl, stats.json, validation.json, verify.json, run.log and
                                the machine-readable results of experiments.report (paper/data/*)
  measured.zip                  outputs of experiments.measured (only if --measured folders are given)
  manifest.json                 provenance record and SHA-256 of every file inside the zips
  README.md                     layout, licences and how to load the files

The zips store paths relative to --results, so unpacking them all in one folder recreates the results tree
that experiments.report reads.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openplasmofluid import provenance  # noqa: E402

FAMILIES = ["F1", "F2", "F3A", "F3B", "F4"]


def _zip(out: Path, root: Path, files: list[Path], manifest: dict) -> None:
    files = sorted(f for f in files if f.is_file())
    if not files:
        print(f"  {out.name}: nothing to pack, skipped")
        return
    # npz shards are already compressed; store them, deflate the text files
    with zipfile.ZipFile(out, "w", allowZip64=True) as z:
        for f in files:
            rel = str(f.relative_to(root))
            comp = zipfile.ZIP_STORED if f.suffix == ".npz" else zipfile.ZIP_DEFLATED
            z.write(f, rel, compress_type=comp)
            manifest[f"{out.name}:{rel}"] = provenance.sha256(f)
    print(f"  {out.name}: {len(files)} files, {out.stat().st_size / 1e9:.2f} GB")


README = """# OpenPlasmoFluid 0.7.0: datasets and results of the benchmark study

Data: CC BY 4.0. Code (https://github.com/bojesomo/OpenPlasmoFluid, archived separately): Apache-2.0.
Produced with openplasmofluid 0.7.0 (physics revision 2); `manifest.json` records the package version, git
commit, library versions and the SHA-256 of every file inside the zips (keys are `<zip>:<path>`).

Unpack all zips in one folder to recreate the results tree:

| Zip | Contents |
|---|---|
| `data_<F>.zip` | `data/<F>/train_00X.npz` (10 x 10,000 designs), `test_200.npz`, `val_100.npz` (F1, F2, F4), `holdout_30X.npz` (5 x 5,000, for T2R certificates) |
| `tasks.zip` | `tasks/<F>_<T>.npz` for T1, T1N, T1P, T1H, T2X, T2R, T3, T4 |
| `ood.zip` | `ood/<F>_<rule>/task_T1.npz` and `test_heldout.npz`; rebuild the reduced training shard with `python -m tasks.ood` |
| `runs.zip` | `runs/<run id>.npz` (proposals `design_raw (n_targets, M, d)`) and `.inst.npz` (per-target scores) |
| `tuning.zip` | `tuning/`: configurations, validation tasks and runs, `leaderboard.jsonl`, `best.json` |
| `results.zip` | `leaderboard.jsonl` (one row per run), `stats.json`, `validation.json`, `verify.json`, `run.log`, `paper/data/` (`leaderboard.csv`, `per_target_scores.csv`, `paired_stats.json`, `reachability.json`, ...) |
| `measured.zip` | comparison with measured colloid spectra (`experiments.measured` outputs), if present |

Shard schema (keys, shapes, units): `docs/datasheet.md` in the code repository. Load a shard with
`numpy.load(path, allow_pickle=False)` or `openplasmofluid`'s loaders; regenerate the tables and figures with
`python -m experiments.report --config experiments/configs/benchmark.yaml --out paper --npj` after setting
`out:` in the config to the unpacked folder.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/benchmark")
    ap.add_argument("--out", default="deposit")
    ap.add_argument("--measured", nargs="*", default=[], help="experiments.measured output folders")
    a = ap.parse_args(argv)
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = {}
    for F in FAMILIES:
        _zip(out / f"data_{F}.zip", res, list((res / "data" / F).glob("*.npz")), man)
    _zip(out / "tasks.zip", res, list((res / "tasks").glob("*.npz")), man)
    _zip(out / "ood.zip", res, [f for f in (res / "ood").rglob("*.npz") if not f.name.startswith("train_")], man)
    _zip(out / "runs.zip", res, list((res / "runs").glob("*.npz")), man)
    _zip(out / "tuning.zip", res, [f for f in (res / "tuning").rglob("*") if not f.name.endswith(".lb.json")], man)
    top = [res / n for n in ("leaderboard.jsonl", "stats.json", "validation.json", "verify.json", "run.log")]
    _zip(out / "results.zip", res, top + list((res / "paper" / "data").glob("*")), man)
    if a.measured:
        files = [f for d in a.measured for f in Path(d).rglob("*") if f.is_file()]
        common = Path(*Path(a.measured[0]).resolve().parts[:-1])
        _zip(out / "measured.zip", common, [f.resolve() for f in files], man)
    old = json.loads((res / "manifest.json").read_text()) if (res / "manifest.json").exists() else {}
    record = {"provenance": old.get("provenance") or provenance.record(),
              "transport_net": old.get("transport_net"), "files": man}
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    (out / "README.md").write_text(README)
    print(f"wrote {out}/manifest.json ({len(man)} files) and {out}/README.md")


if __name__ == "__main__":
    main()
