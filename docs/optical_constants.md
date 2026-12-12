# Optical constants and particle optics (v0.7.0, physics revision 2)

All tabulated data come from the refractiveindex.info database (CC0) and are shipped in
`openplasmofluid/materials/tables/`. The wavelength grid is 300-2500 nm. `python -m experiments.verify
--checks optics` prints the table below with the exact ranges read from the files.

| Material | Default source | Range in file | Inside the table | Outside the table |
|---|---|---|---|---|
| Au | Johnson & Christy 1972 (evaporated film) | 188-1937 nm | linear in n, log-linear in k | Drude fit to the table above 1000 nm (eps_inf, wp, gamma) |
| Ag | Johnson & Christy 1972 | 188-1937 nm | as Au | as Au |
| Cu | Johnson & Christy 1972 | 188-1937 nm | as Au | as Au |
| H2O | Segelstein 1981 | 0.034-10^7 nm | linear in n, log-linear in k | not needed |
| SiO2 | Malitson 1965 (dispersion formula) | 210-6700 nm | formula | not needed |
| TiO2 | **Siefke et al. 2016 (ALD film), new in v0.7** | 120 nm-125 um | linear in n, log-linear in k | not needed |
| ITO, ATO, Cs_xWO3, Cu2-xS | Drude model, representative literature parameters (`materials/drude.py`) | analytic | - | - |

v0.6 used DeVore 1951 (rutile, 430-1530 nm, no absorption) for TiO2, held constant outside its range;
it is kept as `TiO2_DeVore` for comparison.

## Size (surface) damping
Metals: gamma(r) = gamma_bulk + A v_F / r with A = 1 (free-electron parameters in
`materials/size_correction.py`). Drude semiconductors: the same form with v_F computed from n_e and m*.
For spheroids, v0.7 uses the radius r_eff = 3V/S of the Coronado-Schatz effective path
(L_eff = 4V/S); it equals r for spheres. v0.6 used the smallest semi-axis, which over-damps elongated
particles. Core-shell shells use the shell thickness (at least 0.5 nm).

## Spheroids
Default (`particle.gans.SPHEROID_MODEL = "kuwata"`): the Kuwata et al. (Appl. Phys. Lett. 83, 4625,
2003) polarisability with size-dependent depolarisation and radiative terms; extinction from the
optical theorem, C_ext = k/3 Sum Im alpha_i, scattering C_sca = k^4/(6 pi) (1/3) Sum |alpha_i|^2 and
absorption C_abs = C_ext - C_sca, so energy is conserved by construction.
Orientation average over random orientations, normal incidence.
Checked against Mie theory in the sphere limit (`experiments.verify --checks spheroid`); optionally
against an EBCM T-matrix for spheroids (`--tmatrix`, needs `pip install pytmatrix` and gfortran).
`"mlwa"` (Meier-Wokaun) and `"quasistatic"` (v0.6) remain available for ablations.

Bounds: the short semi-axis of rods and plates is at least 2.5 nm
(`design_space.MIN_PLATE_HALF_THICKNESS_NM`, `MIN_ROD_SEMI_MINOR_NM`). Designs whose smallest feature
is below 5 nm are flagged `idealised` in every shard.

## Alternative optics for the T1H (higher-fidelity mismatch) task
`openplasmofluid.materials.set_optics("alt")`: Olmon et al. 2012 single-crystal Au, Yang et al. 2015 Ag,
McPeak et al. 2015 Cu, Drude damping x1.3, 32-point adding-doubling and 15 size-quadrature nodes,
reference engine. Targets are simulated with these settings; methods and the judge keep the defaults.

## Transport
Adding-doubling (iadpython) with 16 quadrature points (`transport.QUAD_PTS`, v0.6: iadpython default 4),
glass walls (n = 1.5) and water (n = 1.33), Fresnel boundaries, normal incidence. Checked against 32
points and against a Monte Carlo photon transport with glass walls (`transport.monte_carlo.transmit_walls`).
`T_dir` is the internal ballistic transmittance exp(-tau) inside the fluid, not a detector quantity.
