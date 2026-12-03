# ESA SpOC 2: Quantum Communications Constellations

University project — Design and Analysis of Algorithms.

## Problem
Minimize communication cost J1 and infrastructure cost J2 for two Walker constellations, satisfying both ESA inequality constraints. The official score is 10,000 times the hypervolume relative to (1.2, 1.4); the submission contains up to 100 decision vectors.

## Method
Mixed-variable differential evolution with multiple infrastructure cost budgets, local refinement, logarithmic quality parameters, integer repair and an external Pareto archive. The ESA evaluator is used unchanged. This is a heuristic, not a proof of global optimality.

## Run on Kaggle
Import `quantum_communications.ipynb`, attach the original `spoc2data` dataset (`constellations_udp.py` and `rovers.txt`), enable Internet, then execute cells in order. Change the dataset path if necessary. Setup uses Micromamba, Python 3.10, PyKEP 2.6.4 and dependencies. `optimize.py` is the readable optimizer source; the notebook writes a copy of it to the working directory. If changing the source, also update the notebook copy.

## Original baseline (recorded notebook output, rounded)
| Configuration | J1 | J2 |
|---|---:|---:|
| ESA example | 8.35789 | 0.014 |
| Small | 15.9988 | 0.00016 |
| Medium | 0.9483 | 0.048 |
| Large | 0.7421 | 2.0 |

Only Medium contributes to hypervolume, about 3402.98. New optimization results are not yet measured. Run the notebook and record evaluation count, runtime, hypervolume, and actual ESA validation score before reporting improvements.

## Output
`results/archive.json` (checkpoint), `results/pareto.csv`, `results/pareto.png`, and `results/submission.json`. Save/download the archive and restore it for later sessions. Submit the JSON through ESA's platform, not GitHub. Do not publish private tokens or credentials.

## Sources
- [Official ESA challenge](https://optimize.esa.int/challenge/spoc-2-quantum-communications-constellations/About)
- [Official ESA repository](https://github.com/esa/SpOC2)
- [Optimization tutorial for this challenge](https://github.com/dietmarwo/fast-cma-es/blob/master/tutorials/ESAChallenge.adoc) (reference for future acceleration; not copied into this implementation).

Official evaluator and data are not bundled; obtain them from the challenge or attach your existing Kaggle dataset.
