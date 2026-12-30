# Protocol of the study

Written on 2026-12-29 12:36 (UTC+6), before any instance with root seed 20261230 was generated.

1. The adaptive rule was developed on instances of another root seed (770001): 8 synthetic functions in
   10, 20 and 50 dimensions and 9 beamforming problems, 30 instances each. In four rounds, 44 variants of the
   rule were compared with the projection operator. The rule of `WallRule` with `AHR = dict(ema=0.70,
   curv="alternate", shorten="reversal")` had the largest average difference between significant wins and
   losses over 20 random divisions into tuning and evaluation instances, among the variants that act only at a wall.
2. The safety margin was reduced from 1e-6 to 1e-10 for all geometric operators, because the larger margin
   limited the attainable accuracy when the solution lies on a wall.
3. The rule, all parameters, the tuning grid, the test problems and the statistical tests are fixed from now on.
   Step multipliers are selected on the tuning stage and applied to the test stage without changes.
4. Primary comparisons: AHR against Proj, Riem, Chord (same base optimizer) and RCG+Esc; paired Wilcoxon tests,
   Holm correction within each family, alpha = 0.05.
5. The earlier rule (AIMD) and AHR without shortening (Extend) are reported as ablations.

SHA-256 of the code at that time:
40af07b595711542d80e38d4347cf16ed547d5411f07b329cb48863128c73f3a  ahr_core.py
58ee0652a8507adaf6ceeec8aadae972d66348b8b11c2eddd6fcf75b53163213  run_study.py

After a short trial of the pipeline (`--quick`), only the loader of the Ionosphere and Sonar data was changed, so that a
local copy can be used; the hash above includes this change.
