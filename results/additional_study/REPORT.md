# Generalisation study of AHR

Entries are significant wins / not significant / significant losses of AHR (paired Wilcoxon tests, Holm correction within each experiment, level 0.05). `frozen`: step multipliers of the main study, not changed. `tuned`: multipliers selected on separate instances of the same suite.

## 1. New problem families and higher dimension (D = 20, 100, 200)

| Experiment | against | GD | Mom | Adam | BB | all |
|---|---|---|---|---|---|---|
| new families, tuned | Proj | 14 / 10 / 0 | 12 / 10 / 2 | 11 / 12 / 1 | 6 / 18 / 0 | **43 / 50 / 3** |
|  | Riem | 17 / 7 / 0 | 17 / 7 / 0 | 9 / 15 / 0 | 7 / 17 / 0 | **50 / 46 / 0** |
|  | Chord | 14 / 10 / 0 | 9 / 8 / 7 | 1 / 23 / 0 | 15 / 9 / 0 | **39 / 50 / 7** |
| new families, frozen | Proj | 13 / 10 / 1 | 19 / 5 / 0 | 6 / 18 / 0 | 6 / 18 / 0 | **44 / 51 / 1** |
|  | Riem | 13 / 9 / 2 | 19 / 5 / 0 | 7 / 16 / 1 | 7 / 17 / 0 | **46 / 47 / 3** |
|  | Chord | 12 / 10 / 2 | 8 / 16 / 0 | 0 / 23 / 1 | 15 / 9 / 0 | **35 / 58 / 3** |
| main functions, high dimension, tuned | Proj | 13 / 3 / 0 | 9 / 3 / 4 | 5 / 11 / 0 | 7 / 8 / 1 | **34 / 25 / 5** |
|  | Riem | 14 / 2 / 0 | 6 / 9 / 1 | 2 / 14 / 0 | 5 / 11 / 0 | **27 / 36 / 1** |
|  | Chord | 13 / 3 / 0 | 6 / 8 / 2 | 0 / 13 / 3 | 8 / 8 / 0 | **27 / 32 / 5** |
| main functions, high dimension, frozen | Proj | 13 / 3 / 0 | 9 / 3 / 4 | 3 / 8 / 5 | 7 / 8 / 1 | **32 / 22 / 10** |
|  | Riem | 14 / 2 / 0 | 9 / 3 / 4 | 0 / 11 / 5 | 5 / 11 / 0 | **28 / 27 / 9** |
|  | Chord | 13 / 3 / 0 | 6 / 8 / 2 | 1 / 13 / 2 | 5 / 11 / 0 | **25 / 35 / 4** |

Geometric mean of the ratio median(AHR) / median(Proj); below 1 means a smaller gap for AHR:

| Suite | GD | Mom | Adam | BB |
|---|---|---|---|---|
| new families, tuned | 0.0169 | 0.0447 | 0.647 | 0.209 |
| new families, frozen | 0.0273 | 0.0239 | 0.954 | 0.209 |
| main functions, high dimension, tuned | 0.117 | 0.495 | 0.879 | 0.897 |
| main functions, high dimension, frozen | 0.117 | 0.495 | 1.33 | 0.897 |

The theory predicts a gain only for solutions on a wall with a non-zero gradient (Ext-Cigar, Indef-Quad, Logistic, Inn-LSQ). Against Proj, tuned:

- predicted families: 30 / 17 / 1
- other new families: 13 / 33 / 2

| Family | D = 20 | D = 100 | D = 200 |
|---|---|---|---|
| Griewank | 1 / 3 / 0 | 2 / 2 / 0 | 2 / 2 / 0 |
| Zakharov | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |
| Discus | 2 / 2 / 0 | 2 / 2 / 0 | 3 / 1 / 0 |
| PhaseRet | 0 / 4 / 0 | 0 / 3 / 1 | 1 / 2 / 1 |
| Ext-Cigar | 3 / 1 / 0 | 3 / 1 / 0 | 3 / 1 / 0 |
| Indef-Quad | 3 / 1 / 0 | 4 / 0 / 0 | 3 / 1 / 0 |
| Logistic | 0 / 4 / 0 | 1 / 3 / 0 | 1 / 3 / 0 |
| Inn-LSQ | 3 / 1 / 0 | 3 / 0 / 1 | 3 / 1 / 0 |
| Rot-Rastrig | -- | 1 / 3 / 0 | 4 / 0 / 0 |
| Rot-Ackley | -- | 0 / 4 / 0 | 1 / 2 / 1 |
| Rot-Levy | -- | 3 / 1 / 0 | 3 / 1 / 0 |
| Rot-Ellips | -- | 3 / 1 / 0 | 2 / 2 / 0 |
| Bnd-Rosenbr | -- | 2 / 2 / 0 | 2 / 2 / 0 |
| Ext-Ellips | -- | 3 / 0 / 1 | 2 / 1 / 1 |
| InB-Rosenbr | -- | 2 / 2 / 0 | 2 / 2 / 0 |
| Inn-Ellips | -- | 2 / 1 / 1 | 2 / 1 / 1 |

Mean ranks, new families: AHR-BB 3.42, Proj-BB 4.65, Riem-BB 4.67, AHR-GD 5.62, Chord-BB 7.96, AHR-Mom 8.33 (Friedman p = 7.6e-20, CD = 5.04).

Mean ranks, main functions, high dimension: AHR-BB 2.75, Proj-BB 3.94, Riem-BB 4.00, Chord-BB 5.28, AHR-GD 7.78, AHR-Adam 8.28 (Friedman p = 2.2e-18, CD = 6.17).

## 2. AHR-BB against a spectral projected gradient method with line search (SPG)

SPG may reject trial points, which the rules of the paper do not allow; the rejected points count in the budget.

- new families: AHR-BB against SPG 7 / 17 / 0; Proj-BB against SPG 3 / 19 / 2
- main functions, high dimension: AHR-BB against SPG 9 / 6 / 1; Proj-BB against SPG 7 / 9 / 0

## 3. Noisy gradients (16 functions)

The noise level is the relative root mean square error of the gradient. AHRs averages the curvature estimate.

| Experiment | against | GD | Mom | Adam | BB | all |
|---|---|---|---|---|---|---|
| tuned, level 0 | Proj | 11 / 4 / 1 | 6 / 10 / 0 | 4 / 12 / 0 | 4 / 12 / 0 | **25 / 38 / 1** |
|  | Riem | 11 / 5 / 0 | 10 / 6 / 0 | 3 / 9 / 4 | 4 / 12 / 0 | **28 / 32 / 4** |
|  | Chord | 12 / 4 / 0 | 4 / 11 / 1 | 1 / 13 / 2 | 10 / 6 / 0 | **27 / 34 / 3** |
| tuned, level 0.01 | Proj | 11 / 4 / 1 | 10 / 6 / 0 | 3 / 13 / 0 | 4 / 12 / 0 | **28 / 35 / 1** |
|  | Riem | 9 / 7 / 0 | 5 / 11 / 0 | 2 / 10 / 4 | 4 / 12 / 0 | **20 / 40 / 4** |
|  | Chord | 10 / 5 / 1 | 3 / 11 / 2 | 0 / 13 / 3 | 9 / 7 / 0 | **22 / 36 / 6** |
| tuned, level 0.1 | Proj | 10 / 5 / 1 | 9 / 7 / 0 | 2 / 14 / 0 | 5 / 11 / 0 | **26 / 37 / 1** |
|  | Riem | 10 / 4 / 2 | 8 / 8 / 0 | 1 / 15 / 0 | 5 / 11 / 0 | **24 / 38 / 2** |
|  | Chord | 9 / 5 / 2 | 3 / 10 / 3 | 2 / 13 / 1 | 5 / 10 / 1 | **19 / 38 / 7** |
| tuned, level 0.5 | Proj | 7 / 8 / 1 | 4 / 11 / 1 | 2 / 14 / 0 | 5 / 9 / 2 | **18 / 42 / 4** |
|  | Riem | 7 / 8 / 1 | 4 / 11 / 1 | 1 / 13 / 2 | 5 / 9 / 2 | **17 / 41 / 6** |
|  | Chord | 4 / 11 / 1 | 3 / 11 / 2 | 7 / 8 / 1 | 2 / 11 / 3 | **16 / 41 / 7** |

| Experiment | against | GD | Mom | Adam | BB | all |
|---|---|---|---|---|---|---|
| frozen, level 0 | Proj | 9 / 7 / 0 | 10 / 6 / 0 | 1 / 15 / 0 | 4 / 12 / 0 | **24 / 40 / 0** |
|  | Riem | 7 / 9 / 0 | 10 / 6 / 0 | 1 / 15 / 0 | 4 / 12 / 0 | **22 / 42 / 0** |
|  | Chord | 10 / 6 / 0 | 4 / 11 / 1 | 2 / 14 / 0 | 8 / 8 / 0 | **24 / 39 / 1** |
| frozen, level 0.01 | Proj | 10 / 6 / 0 | 10 / 6 / 0 | 0 / 16 / 0 | 4 / 12 / 0 | **24 / 40 / 0** |
|  | Riem | 9 / 7 / 0 | 10 / 6 / 0 | 0 / 16 / 0 | 4 / 12 / 0 | **23 / 41 / 0** |
|  | Chord | 10 / 5 / 1 | 3 / 11 / 2 | 2 / 14 / 0 | 7 / 9 / 0 | **22 / 39 / 3** |
| frozen, level 0.1 | Proj | 12 / 4 / 0 | 10 / 6 / 0 | 1 / 14 / 1 | 5 / 11 / 0 | **28 / 35 / 1** |
|  | Riem | 11 / 5 / 0 | 9 / 7 / 0 | 0 / 16 / 0 | 5 / 11 / 0 | **25 / 39 / 0** |
|  | Chord | 10 / 4 / 2 | 3 / 10 / 3 | 2 / 14 / 0 | 5 / 10 / 1 | **20 / 38 / 6** |
| frozen, level 0.5 | Proj | 8 / 8 / 0 | 6 / 9 / 1 | 0 / 15 / 1 | 5 / 11 / 0 | **19 / 43 / 2** |
|  | Riem | 8 / 8 / 0 | 7 / 7 / 2 | 0 / 16 / 0 | 4 / 12 / 0 | **19 / 43 / 2** |
|  | Chord | 6 / 6 / 4 | 3 / 11 / 2 | 4 / 12 / 0 | 2 / 7 / 7 | **15 / 36 / 13** |

AHRs against Proj, tuned: level 0: 24 / 36 / 4; level 0.01: 28 / 32 / 4; level 0.1: 24 / 30 / 10; level 0.5: 20 / 39 / 5

## 4. Other shells (new families, frozen multipliers)

| Experiment | against | GD | Mom | Adam | BB | all |
|---|---|---|---|---|---|---|
| shell [3.8,4.0] | Proj | 4 / 4 / 0 | 7 / 1 / 0 | 0 / 8 / 0 | 2 / 6 / 0 | **13 / 19 / 0** |
|  | Riem | 4 / 4 / 0 | 7 / 1 / 0 | 0 / 8 / 0 | 2 / 6 / 0 | **13 / 19 / 0** |
|  | Chord | 4 / 4 / 0 | 3 / 5 / 0 | 1 / 7 / 0 | 5 / 3 / 0 | **13 / 19 / 0** |
| shell [2.0,4.0] | Proj | 5 / 3 / 0 | 6 / 2 / 0 | 1 / 7 / 0 | 2 / 6 / 0 | **14 / 18 / 0** |
|  | Riem | 5 / 3 / 0 | 5 / 3 / 0 | 1 / 7 / 0 | 2 / 6 / 0 | **13 / 19 / 0** |
|  | Chord | 3 / 3 / 2 | 3 / 5 / 0 | 1 / 7 / 0 | 4 / 4 / 0 | **11 / 19 / 2** |
| shell [0.8,1.0] | Proj | 4 / 3 / 1 | 4 / 4 / 0 | 2 / 4 / 2 | 1 / 7 / 0 | **11 / 18 / 3** |
|  | Riem | 4 / 3 / 1 | 5 / 3 / 0 | 2 / 6 / 0 | 1 / 7 / 0 | **12 / 19 / 1** |
|  | Chord | 3 / 4 / 1 | 4 / 3 / 1 | 1 / 7 / 0 | 5 / 3 / 0 | **13 / 17 / 2** |
| shell [0.4,0.6] | Proj | 3 / 4 / 1 | 3 / 5 / 0 | 1 / 5 / 2 | 0 / 8 / 0 | **7 / 22 / 3** |
|  | Riem | 4 / 4 / 0 | 6 / 2 / 0 | 1 / 7 / 0 | 1 / 7 / 0 | **12 / 20 / 0** |
|  | Chord | 2 / 4 / 2 | 3 / 4 / 1 | 1 / 6 / 1 | 4 / 4 / 0 | **10 / 18 / 4** |

Largest step of Proj (limit 0.2): [3.8,4.0]: 0.200069, [2.0,4.0]: 0.200251, [0.8,1.0]: 0.201607, [0.4,0.6]: 0.207055

## 5. Evaluation budget (16 functions, frozen multipliers)

| Experiment | against | GD | Mom | Adam | BB | all |
|---|---|---|---|---|---|---|
| 100 evaluations | Proj | 11 / 5 / 0 | 2 / 2 / 12 | 6 / 10 / 0 | 4 / 12 / 0 | **23 / 29 / 12** |
|  | Riem | 9 / 7 / 0 | 1 / 3 / 12 | 6 / 10 / 0 | 5 / 11 / 0 | **21 / 31 / 12** |
|  | Chord | 15 / 1 / 0 | 0 / 4 / 12 | 1 / 13 / 2 | 5 / 11 / 0 | **21 / 29 / 14** |
| 200 evaluations | Proj | 10 / 6 / 0 | 4 / 4 / 8 | 2 / 14 / 0 | 3 / 13 / 0 | **19 / 37 / 8** |
|  | Riem | 9 / 7 / 0 | 4 / 4 / 8 | 2 / 14 / 0 | 4 / 12 / 0 | **19 / 37 / 8** |
|  | Chord | 11 / 5 / 0 | 1 / 8 / 7 | 0 / 15 / 1 | 7 / 9 / 0 | **19 / 37 / 8** |
| 500 evaluations | Proj | 11 / 5 / 0 | 8 / 6 / 2 | 1 / 14 / 1 | 5 / 11 / 0 | **25 / 36 / 3** |
|  | Riem | 9 / 7 / 0 | 8 / 5 / 3 | 1 / 14 / 1 | 4 / 12 / 0 | **22 / 38 / 4** |
|  | Chord | 11 / 5 / 0 | 3 / 11 / 2 | 0 / 15 / 1 | 7 / 9 / 0 | **21 / 40 / 3** |
| 1000 evaluations | Proj | 10 / 6 / 0 | 10 / 5 / 1 | 1 / 15 / 0 | 4 / 12 / 0 | **25 / 38 / 1** |
|  | Riem | 10 / 6 / 0 | 10 / 5 / 1 | 1 / 15 / 0 | 4 / 12 / 0 | **25 / 38 / 1** |
|  | Chord | 11 / 5 / 0 | 5 / 10 / 1 | 1 / 14 / 1 | 7 / 9 / 0 | **24 / 38 / 2** |
| 2000 evaluations | Proj | 10 / 6 / 0 | 10 / 5 / 1 | 2 / 13 / 1 | 4 / 12 / 0 | **26 / 36 / 2** |
|  | Riem | 9 / 7 / 0 | 11 / 4 / 1 | 1 / 15 / 0 | 4 / 12 / 0 | **25 / 38 / 1** |
|  | Chord | 10 / 6 / 0 | 5 / 10 / 1 | 1 / 14 / 1 | 8 / 8 / 0 | **24 / 38 / 2** |
| 5000 evaluations | Proj | 10 / 5 / 1 | 8 / 7 / 1 | 1 / 14 / 1 | 4 / 12 / 0 | **23 / 38 / 3** |
|  | Riem | 7 / 7 / 2 | 9 / 6 / 1 | 0 / 16 / 0 | 4 / 12 / 0 | **20 / 41 / 3** |
|  | Chord | 7 / 8 / 1 | 4 / 10 / 2 | 1 / 15 / 0 | 7 / 9 / 0 | **19 / 42 / 3** |

## 6. Real data (norm-limited softmax regression, frozen multipliers)

| Experiment | against | GD | Mom | Adam | BB | all |
|---|---|---|---|---|---|---|
| batch=all | Proj | 1 / 2 / 0 | 3 / 0 / 0 | 1 / 2 / 0 | 0 / 3 / 0 | **5 / 7 / 0** |
|  | Riem | 1 / 2 / 0 | 3 / 0 / 0 | 2 / 1 / 0 | 0 / 3 / 0 | **6 / 6 / 0** |
|  | Chord | 1 / 2 / 0 | 1 / 2 / 0 | 1 / 1 / 1 | 3 / 0 / 0 | **6 / 5 / 1** |
| batch=32 | Proj | 0 / 1 / 2 | 2 / 1 / 0 | 0 / 2 / 1 | 0 / 3 / 0 | **2 / 7 / 3** |
|  | Riem | 0 / 2 / 1 | 1 / 2 / 0 | 0 / 1 / 2 | 0 / 3 / 0 | **1 / 8 / 3** |
|  | Chord | 3 / 0 / 0 | 0 / 3 / 0 | 2 / 1 / 0 | 0 / 2 / 1 | **5 / 6 / 1** |

## 7. Feasibility and step limit

- all runs: 255560; evaluations: 278600000
- geometric operators: 200820 runs, 0 infeasible evaluations, 0 steps above the limit
- Proj: 0 infeasible evaluations, 312645 steps above the limit

## Summary against projection

| Experiment | wins / ns / losses | reading |
|---|---|---|
| new families, tuned | 43 / 50 / 3 | AHR mostly better |
| new families, frozen | 44 / 51 / 1 | AHR mostly better |
| main functions, high dimension, tuned | 34 / 25 / 5 | AHR mostly better |
| main functions, high dimension, frozen | 32 / 22 / 10 | AHR mostly better |
| noise 0, tuned | 25 / 38 / 1 | AHR mostly better |
| noise 0.01, tuned | 28 / 35 / 1 | AHR mostly better |
| noise 0.1, tuned | 26 / 37 / 1 | AHR mostly better |
| noise 0.5, tuned | 18 / 42 / 4 | AHR mostly better |
| noise 0, frozen | 24 / 40 / 0 | AHR better |
| noise 0.01, frozen | 24 / 40 / 0 | AHR better |
| noise 0.1, frozen | 28 / 35 / 1 | AHR mostly better |
| noise 0.5, frozen | 19 / 43 / 2 | AHR mostly better |
| shell [3.8,4.0] | 13 / 19 / 0 | AHR better |
| shell [2.0,4.0] | 14 / 18 / 0 | AHR better |
| shell [0.8,1.0] | 11 / 18 / 3 | AHR mostly better |
| shell [0.4,0.6] | 7 / 22 / 3 | mixed |
| 100 evaluations | 23 / 29 / 12 | mixed |
| 200 evaluations | 19 / 37 / 8 | mixed |
| 500 evaluations | 25 / 36 / 3 | AHR mostly better |
| 1000 evaluations | 25 / 38 / 1 | AHR mostly better |
| 2000 evaluations | 26 / 36 / 2 | AHR mostly better |
| 5000 evaluations | 23 / 38 / 3 | AHR mostly better |
| real data, batch=all | 5 / 7 / 0 | AHR better |
| real data, batch=32 | 2 / 7 / 3 | mixed |
