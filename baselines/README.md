# Baselines

Every baseline reads a task file and training shards and writes a proposals file
`design_raw (n_instances, M, d)` plus `train_size`, `forward_calls` and `backend`; it is
scored by re-simulation with `python -m evaluate.run`. All baselines support T1, T2, T2X,
T3 and T4 on every family (F1, F2, F3A, F3B, F4). Shared options: `--M`, `--max-train`,
`--train-seed`, `--seed`, `--backend`, `--device`.

## Backends

PyTorch is the standard backend (`pip install -e ".[torch]"`):

- `--backend auto` (default) uses PyTorch when it is installed, else the NumPy fallback.
  `--backend torch` / `--backend numpy` force one. The NumPy fallback (`common/nn.py`) runs
  the same models with hand-written backprop, so the benchmark itself never requires
  PyTorch; results agree within seed-to-seed variation.
- `--device auto` picks CUDA, then Apple MPS, then CPU; or name one (`cuda:1`).
- `physics_torch` needs PyTorch. `bo` uses BoTorch when installed (`--gp auto`), else
  scikit-learn (`--gp sklearn`).

## Methods

| Folder | Method | Exact model in the loop? | Key options |
|---|---|---|---|
| `knn` | nearest neighbours in the training data | no | |
| `gbt_search` | gradient-boosted-tree surrogate (16 PCA comps + metrics) ranks random designs and mutations of the data's best | no | `--n-random --n-mutations --max-iter` |
| `mlp_surrogate` | MLP surrogate + gradient search over a relaxed (softmax) encoding, annealed ("neural adjoint") | no | `--epochs --starts --steps` |
| `tandem` | inverse network trained through the frozen surrogate (Liu et al. 2018) | no | `--epochs --tandem-epochs` |
| `mdn` | mixture density network p(design \| condition); sample, then rank with the surrogate | no | `--gen-epochs --samples` |
| `cvae` | conditional VAE; sample, then rank | no | `--gen-epochs --samples` |
| `flow_matching` | conditional flow matching (diffusion family), Euler sampling; then rank | no | `--gen-epochs --samples` |
| `physics_torch` | **differentiable physics**: Adam on autodiff gradients through `openplasmofluid.diff` (exact stages 1, 2, 4; learned stage 3), projected onto valid designs | differentiable model | `--starts --random-starts --steps --lr --verify` |
| `bo` | Bayesian optimisation. BoTorch: SingleTaskGP + LogEI (T1-T3), two-output GP + qLogEHVI (T4). sklearn: GP-EI + ParEGO | yes | `--budget --gp --refit-every --n-init --pool` |
| `physics_fd` | L-BFGS-B on the exact model with finite-difference gradients (no autodiff) | yes | `--budget` (hard cap), `--starts` |
| `stage3_surrogate` | surrogate-solver track: pointwise network (log τ, ω, g, n) → (T_hem, R) replacing adding-doubling | — | `--n-designs --n-uniform --n-test` |

Conditions for the generative models: the spectrum's 16 principal components (T1) or the
objective pair (T_ePAR, absorbed kW/m²) for T2/T2X/T3/T4.

## The differentiable forward model (`openplasmofluid/diff`)

- Mie (BHMIE) and coated-sphere (BHCOAT) series, Kuwata spheroids (dipole with dynamic depolarisation and radiation damping), size-dependent damping,
  Drude carriers, log-normal quadrature and the AM1.5G metrics are ported to PyTorch and
  agree with the NumPy reference to ~1e-8 (`tests/test_diff.py`); autodiff gradients agree
  with finite differences to ~1e-8.
- Stage 3 (adding-doubling) is not differentiable in iadpython, so `TransportNet` replaces
  it: the ballistic term exp(−τ) is exact and a pointwise network learns the rest of
  (T_hem, R) from 120,000 adding-doubling labels. Spectrum error ≈ 5e-4, T_ePAR error
  < 1e-3. It is trained once (~5 min on two CPU cores, faster on GPU) and cached in
  `~/.cache/openplasmofluid/`.
- One forward + backward pass costs 9–90 ms per design (family-dependent), less than one
  reference simulation.
- `physics_torch` reports `forward_calls = 0` unless `--verify K` re-ranks with the exact
  model; its differentiable-model evaluations are printed. Proposals are always scored by
  exact re-simulation.

## Notes

- Decoding always repairs candidates into valid designs (bounds, pairing rules, plate
  thickness, total-loading cap or task budget), so validity is 1.0 by construction.
- The 1-D slab has no coupling between wavelengths, so a "neural operator" for stage 3
  reduces to a pointwise network (`stage3_surrogate`, `TransportNet`).
- For BO with one query at a time from a discrete candidate pool and noise-free
  simulations, analytic LogEI equals qLogEI and qLogEHVI equals qLogNEHVI; the cheaper
  forms are used.

