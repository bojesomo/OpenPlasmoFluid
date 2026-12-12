# OpenPlasmoFluid documentation

- Overview, install and pipeline: `../README.md`
- Benchmark specification (families, tasks, metrics, baselines): the OpenPlasmoFluid spec document
- Physics references: module docstrings in `openplasmofluid/` (each cites its sources)
- Adding a baseline: write `baselines/<name>/run.py` that reads a task file and writes
  `design_raw (n_targets, M, d)` in the family's raw columns (see `openplasmofluid/design_space.py`),
  then score it with `python -m evaluate.run`.
- Adding a family: add a `FamilySpec` to `design_space.FAMILIES` and a config in `generate/configs/`.
