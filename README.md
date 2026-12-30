# Adaptive Homotopy Retraction (AHR) on spherical shells

Code and raw results for the article

> Md. Rashedul Islam, *Adaptive Homotopy Retractions for Step-Bounded, Feasible Optimization over Annular Domains*.

The study compares boundary operators for first-order optimization on the shell
`{ x : R_in <= ||x|| <= R_out }` when every evaluated point must be feasible, every step has a length limit, and no
line search is allowed.

An archived copy of the code and the results is stored in Mendeley Data: https://doi.org/10.17632/98xw8j4yyn.1

## Contents

| Path | Content |
|---|---|
| `code/` | all programs, the two protocols and the summary of the development rounds |
| `results/main_study/` | raw results, statistics, tables and figures of the main study (138,490 runs) |
| `results/additional_study/` | the same for the additional study (255,560 runs): new functions, D = 100 and 200, noisy gradients, other shells and budgets, real data |
| `requirements.txt` | Python packages |

## Files in `code/`

| File | Content |
|---|---|
| `ahr_core.py` | problems, boundary operators, base optimizers, evaluation counter and feasibility audit |
| `check_core.py` | fast checks: gradients, exact optima, feasibility, step cap, random streams |
| `run_study.py` | runs every experiment and stores raw CSV files |
| `analyse_study.py` | statistics, LaTeX tables, figures and `manuscript_numbers.csv` |
| `PROTOCOL.md` | rule, plan of the tests and checksums of the code, written before the runs |
| `gen_core.py` | new problems, noisy gradients and secondary methods of the additional study |
| `run_general.py`, `check_general.py` | runs and fast checks of the additional study |
| `analyse_general.py`, `tables_general.py` | statistics and report; tables and figure of the paper |
| `PROTOCOL_GENERAL.md` | experiments, prediction and checksums, written before the runs of the additional study |
| `development_summary.csv` | average wins and losses of all rule variants in the four development rounds |

## Requirements

Python 3.10 or later.

```bash
pip install -r requirements.txt
cd code
```

## Run

```bash
python check_core.py
python run_study.py --out quick --quick     # about 3 minutes, tests the whole pipeline
python run_study.py --out results           # about 30 minutes to 4 hours with two processes, depending on the CPU
python analyse_study.py --out results
```

Additional study (new functions, D = 100 and 200, noisy gradients, other shells and budgets, real data):

```bash
python check_general.py
python run_general.py --out results_general     # 108 minutes with eight processes on Google Colab
python analyse_general.py --out results_general
python tables_general.py --out results_general
```

An interrupted run continues from the finished blocks in `results/blocks` when the same command
is started again. The Ionosphere and Sonar data are downloaded from OpenML, so the first run needs
an internet connection. If `data/Ionosphere.csv` and `data/Sonar.csv` (features only, no header) exist beside
the code, these files are used instead.

## Experiments

| Stage | Purpose | Instances |
|---|---|---|
| development | choice of the adaptive rule, other root seed | not part of the reported results |
| tuning | one step multiplier per method, grid 0.25 to 16 | 10 per problem and dimension, never used again |
| test | 8 synthetic problems, D = 10, 20, 50 | 30 paired runs |
| sensitivity | shell thickness, step cap, inner radius, components of the AHR rule | 20 runs |
| escape | no escape, half of the coordinates, all coordinates | 20 runs |
| beamforming | 9 simulated problems | 30 paired runs, 10 separate tuning instances |
| robust PCA | evaluations needed to reach the common optimum | 20 runs |
| timing | CPU time with a very cheap objective | 25 repetitions, one process |

Every (stage, problem, dimension, run, purpose) has its own random stream
(`numpy.random.SeedSequence`, root seed 20261230). All methods of one run receive the same start
point, the same problem instance and the same escape directions. Each process uses one thread;
this is set at the top of `ahr_core.py`.

## Operators

`Proj` projection, `Riem` Riemannian arc (lambda = 0), `Chord` chord step (lambda = 1), `AHR` curvature rule
(class `WallRule`), `Extend` AHR that never shortens the arc, `AIMD` earlier rule with fixed increments, `Fix` constant
lambda.

## Output of a run

| Path | Content |
|---|---|
| `blocks/*.csv` | raw data, one row per run (`*.csv.gz` in this repository) |
| `tables/*.tex` or `paper/*.tex` | LaTeX tables of the article |
| `figures/*.pdf` or `paper/*.pdf` | figures |
| `csv/*.csv` | statistics behind the tables |
| `manuscript_numbers.csv` | numbers of the main study that are quoted in the text |
| `REPORT.md` | outcome of every experiment of the additional study |
| `environment.json` | hardware and package versions of the run |

## Repeating the results

The CSV files in `results/` are the reference for the article. The raw data in `blocks/` are
compressed. The statistics can be computed again from them without new runs:

```bash
gunzip ../results/*/blocks/*.csv.gz
python analyse_study.py --out ../results/main_study
python analyse_general.py --out ../results/additional_study
python tables_general.py --out ../results/additional_study
```

A new run on the same package versions gives
the same instances, but the last digits of floating-point sums depend on the processor and on the
linear-algebra library. On problems with many local minima such a difference can lead one run to
another local minimum, so single runs can differ between machines.

## Licence

MIT, see `LICENSE`.
