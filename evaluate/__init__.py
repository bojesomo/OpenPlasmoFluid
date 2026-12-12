"""Scoring by re-simulation: every proposed design is run through the reference
forward model and compared with the target. Ground-truth designs are never used
for scoring, because many designs can produce the same spectrum.

  python -m evaluate.run --task tasks/F1_T1.npz --proposals runs/knn_F1_T1.npz --name knn --workers 4

Proposal file: npz with `design_raw` of shape (n_targets, M, d) in the family's raw columns.
"""
