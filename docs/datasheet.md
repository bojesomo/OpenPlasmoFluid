# Datasheet and schema: OpenPlasmoFluid datasets (v0.7.0, physics revision 2)

Licence: data CC BY 4.0; code Apache-2.0. Every file is listed with its SHA-256 in `manifest.json`,
together with the package version, physics revision, git commit and library versions that produced it.

## Motivation and composition
Simulated optical spectra of aqueous plasmonic nanofluids held in a glass channel, for benchmarking
inverse design. Five families: F1 spheres, F2 core-shell spheres, F3A prolate spheroids (rods),
F3B oblate spheroids (plates), F4 blends of up to three species. No measured data and no personal data.

## Shards
`data/<F>/train_XXX.npz` (10 x 10,000 designs, seeds 0-9), `test_200.npz` (5,000),
`holdout_30X.npz` (5 x 5,000, seeds 300-304; used only for T2R certificates), `val_100.npz` (5,000; F1, F2 and F4 only;
tuning only). A shard is reproducible from `(family config, split, seed, n)`:
`python -m generate.run --config generate/configs/F1.yaml --split train --seed 0 --n 10000 --out ...`

## Arrays in each shard (N designs, W wavelengths)
| key | shape | meaning |
|---|---|---|
| `design_raw` | (N, d) | design vector in raw physical units (see `openplasmofluid/design_space.py`); F4 slots are in canonical order |
| `design_norm` | (N, d) | the same, scaled to [0, 1] by the family bounds |
| `min_feature_nm` | (N,) | smallest radius, semi-axis or shell thickness |
| `idealised` | (N,) | `min_feature_nm < 5`: relies on bulk optical constants with size damping |
| `wl_nm` | (W,) | wavelength grid, 300-2500 nm |
| `T_hem` | (N, W) | hemispherical (total) transmittance of channel + walls |
| `T_dir` | (N, W) | internal ballistic transmittance exp(-tau) inside the fluid (not a detector quantity) |
| `A` | (N, W) | absorptance (fluid + particles) |
| `R` | (N, W) | total reflectance |
| `metrics` | (N, K) | scalar metrics, names in `meta.metric_keys` (T_PAR, T_ePAR, R:FR, blue fraction, T_UVA, absorbed_W, absorbed_particles_W and its PAR/FR/NIR/IR split, absorbed_fluid_W, ...) |
| `meta` | json | family, version, physics provenance, solar spectrum, tier, timing |

Units: transmittance and reflectance dimensionless in [0, 1]; powers in W m^-2 of channel aperture under
the AM1.5G reference spectrum at normal incidence. "absorbed_particles_W" is optical power absorbed by
the particles (not useful heat).

## Known limitations
Idealised model (no aggregation, no shape dispersion beyond the size quadrature, normal incidence, no
interface roughness). Plates and rods are bounded to a 2.5 nm minimum semi-axis; designs with semi-axes
below ~5 nm rely on bulk optical constants with a size-damping correction and are flagged
`idealised=True`. Drude parameters of ITO, ATO, Cs_xWO3 and Cu2-xS are representative literature values.
