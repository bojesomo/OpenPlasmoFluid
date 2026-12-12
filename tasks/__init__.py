"""Task definitions. v0.1 implements T1 (spectrum matching) and T2 (band constraints).

Build a task file from the official test split:
  python -m tasks.build --task T1 --test "data/F1/test_*.npz" --n 100 --seed 0 --out tasks/F1_T1.npz
  python -m tasks.build --task T2 --test "data/F1/test_*.npz" --n 100 --seed 0 --out tasks/F1_T2.npz

T1: input target T_hem(lambda); output M designs; scored by re-simulation error.
T2: input lower bounds on T_ePAR and on absorbed_particles_W (feasible by
    construction: derived from a real test design with a margin); output M designs;
    scored by success rate.
T3-T7 (crop profiles, Pareto, robust, characterisation, dynamic) are planned.
"""
IMPLEMENTED = ("T1", "T2", "T2X", "T2R", "T3", "T4")
