# Changelog

## 0.7.1 (2026-12-17)

No change to the simulation code (physics revision 2) or to the data generated with 0.7.0.

- Reports: comparison tables, paired statistics, the reachability table and the cost table use full-size runs
  only; the data-efficiency runs (smaller training sets) had been averaged into some of them
  (`experiments.report_revision.comparison_rows`).
- Cost reporting: the cost table's "Run" column is the same per-target wall time as the equal-cost figure;
  learned baselines and the TransportNet now record their training time separately.
- Tests: `tests/test_lossless.py` checks energy conservation of the Kuwata spheroid model (a lossless particle
  has C_ext = C_sca) in the reference and differentiable implementations.
- `scripts/reproduce_table_entry.sh`: downloads the archive from Zenodo and reproduces two entries of the
  paper's Table 2.
- Small fixes: escaping in generated tables, "Kuwata" instead of "Gans" in documentation.

## 0.7.0 (2026-12-12)

Release used to generate the data and results of the paper (physics revision 2).
