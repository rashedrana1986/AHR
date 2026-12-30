# Protocol of the generalisation study

Written on 2026-12-29 14:50 (UTC+6), before the full run. Only a trial with 2 or 3 runs per setting had been made to
test the code; no method and no parameter was changed after it.

1. AHR, the other operators, the base optimizers and all parameters are those of the main study. `ahr_core.py` and
   `run_study.py` are identical to the files used there (checksums below).
2. Experiments:
   - eight problem families that were never used in the development of AHR, D = 20, 100, 200 (30 runs);
   - the eight functions of the main study at D = 100, 200 (30 runs), development had used D = 10, 20, 50;
   - gradients with relative noise 0, 0.01, 0.1, 0.5 on all 16 functions, D = 50 (30 runs);
   - four shells, among them a thick one and one with a small inner radius (20 runs);
   - budgets of 100 to 5000 evaluations, D = 100 (20 runs);
   - softmax regression on three real data sets with full and mini-batch gradients (30 runs).
3. Step multipliers: `frozen` uses the values of the main study; `tuned` selects one value per method on separate instances
   (new families, high dimension and each noise level).
4. Prediction from the theory: AHR gains on the families whose solution lies on a wall with a non-zero gradient (Ext-Cigar,
   Indef-Quad, Logistic, Inn-LSQ). No gain is predicted for Griewank, Zakharov, Discus and PhaseRet.
5. Tests: paired Wilcoxon tests of AHR against Proj, Riem, Chord and RCG+Esc, Holm correction within each experiment,
   level 0.05, pairs closer than 1e-6 count as ties.
6. Secondary methods: SPG (projected spectral gradient with a non-monotone line search, may reject trial points) and AHRs
   (AHR with an averaged curvature estimate, constant 0.70 as in AHR, only for noisy gradients).
7. `REPORT.md` lists every experiment, whatever its outcome.

SHA-256:
40af07b595711542d80e38d4347cf16ed547d5411f07b329cb48863128c73f3a  ahr_core.py
58ee0652a8507adaf6ceeec8aadae972d66348b8b11c2eddd6fcf75b53163213  run_study.py
598edfb3678ca1163ee4fbcf3c40bea7f708572446fdb7e1a8a535b2256ff135  analyse_study.py
84160b6cc504e45865bc75b0e5449d729651d1d66fe9591c8dd232678d818852  gen_core.py
211b74ce82d3a0b07485f22ec7ce149806709f6ee13c9b97b9bdfda16e8d3694  run_general.py
1aecc0d4b8021de7f3e593635b51abf784e3e1c431323ad58f0740a90f9bb33e  analyse_general.py
e32d00d17265e1f182ef53d407dff7f891531ff707a07f3da7ec6fa0ce17eada  check_general.py
