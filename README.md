# OpenPlasmoFluid

OpenPlasmoFluid is an open benchmark for the inverse design of plasmonic nanofluid spectral filters, such as
liquid filters for greenhouses that transmit photosynthetically active light and absorb near-infrared power.
It provides:

- an open forward model, from a design (materials, shapes, size distributions, loadings, channel depth) to
  hemispherical transmittance, reflectance and absorptance spectra (300-2500 nm) and greenhouse metrics;
- a differentiable PyTorch twin of the forward model;
- five design families of simulated filters (F1 spheres, F2 core-shells, F3A rods, F3B plates, F4 blends);
- inverse-design tasks scored by re-simulation (T1 spectrum matching and its mismatch variants T1N, T1P, T1H;
  T2X/T2R metric targets beyond the data and certifiably reachable; T3 crop profiles; T4 Pareto trade-off),
  plus out-of-distribution splits;
- fifteen baselines and a resumable experiment runner that reproduces every table and figure of the paper.

Version 0.7.1 is the version cited in the paper. Its simulation code (physics revision 2) is that of 0.7.0, which generated all data; 0.7.1 corrects the report tables and adds tests and a reproduction check (see `CHANGELOG.md`). The datasets, task files, proposals,
scores and verification record of the paper are archived at Zenodo (DOI in `CITATION.cff`).

## Install

```bash
pip install -e ".[all]"            # PyTorch, BoTorch, pycma, pymoo, matplotlib, pytest
pip install pytmatrix              # optional: the spheroid T-matrix check (needs a Fortran compiler)
pytest -q
python examples/demo_spectra.py    # demo_spectra.png + demo_metrics.csv
```

For exact reproduction, `requirements-lock.txt` and `environment.yml` pin the versions used in the paper, and
`scripts/reproduce.sh` installs them in a fresh virtual environment and runs everything:

```bash
bash scripts/reproduce.sh smoke    # about 1 h on 4 cores: every stage on tiny shards
bash scripts/reproduce.sh full     # the paper (several days on a 20-core workstation; resumable)
```

## Reproducing the paper

**Quick check from the public archive** (about 15 minutes, no sign-in): `bash scripts/reproduce_table_entry.sh`
downloads the F1 data, the tasks and the archived proposals from Zenodo
([doi:10.5281/zenodo.25124583](https://doi.org/10.5281/zenodo.25124583)), runs k-NN lookup on spheres/T1 from
scratch, re-scores the archived hybrid proposals and compares both with main Table 2.


```bash
python -m experiments.run    --config experiments/configs/benchmark.yaml        # all stages, resumable
python -m experiments.report --config experiments/configs/benchmark.yaml --out paper --npj
```

`experiments.run` generates the five families, builds the tasks, runs every grid (main comparison,
simulator-in-the-loop methods, mismatch, cost curves, ablations, data efficiency, reachability reference,
tuning and tuned reruns, out-of-distribution splits), then the verification checks (`experiments.verify`) and a
manifest with the SHA-256 checksum of every file. Each step runs in its own process group with a time limit,
and completed runs are skipped on restart. `experiments.report` writes the LaTeX tables, PDF figures and
machine-readable results (`leaderboard.csv`, `per_target_scores.csv`, `paired_stats.json`, ...).

Useful single stages:

```bash
python -m experiments.run --config experiments/configs/benchmark.yaml --stage runs --grid main --dry-run
python -m experiments.verify --out results/benchmark/verify.json --data-root results/benchmark/data --tmatrix
python -m experiments.redo --config experiments/configs/benchmark.yaml --check     # non-finite scores per family
```

## Forward model

```
design -> [1] particle optics -> [2] ensemble + base fluid -> [3] slab transport -> [4] greenhouse metrics
```

| Stage | Implementation |
|---|---|
| Optical constants | Au, Ag, Cu: Johnson and Christy (1972), Drude extension beyond 1937 nm, size-dependent damping. Water: Segelstein (1981). SiO2: Malitson (1965). TiO2: Siefke et al. (2016). ITO, ATO, CsxWO3, Cu2-xS: Drude model with the carrier density as a design variable (representative parameters, see `docs/optical_constants.md`). |
| 1. Particle | Spheres (Mie) and core-shells (Bohren-Huffman coated sphere). Rods and plates: randomly oriented spheroids with the Kuwata et al. (2003) polarisability, extinction from the optical theorem and absorption as extinction minus scattering; damping radius 3V/S; shortest semi-axis at least 2.5 nm. |
| 2. Ensemble | Log-normal size distributions by Gauss-Hermite quadrature, up to three species per blend, base-fluid absorption. |
| 3. Transport | Adding-doubling (iadpython, 16 quadrature directions) for a fluid slab between glass walls, giving hemispherical T and R; a batched PyTorch port (`transport/ad_torch.py`) and a Monte Carlo tier with walls for verification. |
| 4. Metrics | ASTM G173 AM1.5G: T_PAR, T_ePAR, T_FR, PPFD, colour fractions, R:FR, T_UVA, T_NIR, T_solar, absorbed power (total and particle-only), selectivity. |

`experiments.verify` checks the model: sphere limit against Mie theory, spheroids against an EBCM T-matrix
solver over the rod and plate design ranges, quadrature convergence and Monte Carlo agreement of the transport,
the twin against the reference model, the twin's training-domain coverage, autodiff against finite-difference
gradients, and dataset audits (near-duplicates, canonical blend order, decoder validity).

The differentiable twin (`openplasmofluid/diff`) runs stages 1, 2 and 4 exactly in PyTorch and replaces stage 3
by `TransportNet`, a pointwise network trained on adding-doubling; its weights are checksummed with every result.

## Baselines

| Group | Baselines |
|---|---|
| Data only | k-NN lookup, GBT surrogate search, MLP surrogate + gradients, tandem network, direct regression, mixture density network, conditional VAE, flow matching |
| Differentiable physics | gradient search through the twin (`physics_torch`), hybrid flow-matching starts + gradients (`hybrid`) |
| Simulator in the loop | Bayesian optimisation (BoTorch), finite-difference L-BFGS-B, differential evolution, CMA-ES, NSGA-II (`evo`) |

Every baseline reads a task file and writes proposals `design_raw (n_targets, M, d)`; `evaluate.run` scores them
by re-simulation. See `baselines/README.md`.

## Layout

| Path | Contents |
|---|---|
| `openplasmofluid/` | forward model (`materials/`, `particle/`, `ensemble.py`, `transport/`, `solar/`, `metrics.py`), design spaces, crop profiles, differentiable twin (`diff/`) |
| `generate/` | data generation (`run.py`, one config per family) |
| `tasks/` | task builders (T1-T4, mismatch variants, T2R), Pareto utilities, OOD splits |
| `baselines/` | the fifteen baselines |
| `evaluate/` | re-simulation scoring and leaderboards |
| `loaders/` | NumPy and PyTorch loaders |
| `experiments/` | runner, report, verification, tuning, measured-colloid comparison, configs |
| `docs/` | datasheet (schema, licences), optical-constant provenance, and the laboratory manual for validating the model against measured nanofluids (`lab_manual.md`) |
| `scripts/reproduce.sh` | clean-install reproduction |
| `tests/` | unit and pipeline tests |

## Licence and citation

Code: Apache-2.0 (`LICENSE`). Data on Zenodo: CC BY 4.0. Please cite the software and the article
(`CITATION.cff`).
