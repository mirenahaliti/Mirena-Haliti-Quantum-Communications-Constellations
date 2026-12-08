# Quantum Communications Constellations – ESA SpOC-2

Zgjidhje për sfidën ESA SpOC-2: optimizim i konstelacioneve satelitore për komunikim kuantik.

## Rezultati
- **Score final: -6328.12** (hypervolume × 10000)
- 100/100 vektorë të vlefshëm
- Filloi me -6312.61, u përmirësua me algoritmit e ri

## Algoritmi
- **MOEA/D** (Multi-Objective EA with Decomposition): kërkon njëkohësisht konfigurues të ndryshëm Walker
- **Vlerësues i vektorizuar** (`fast_qkd.py`): ~100x më shpejt se funksioni zyrtar ESA
- **Inicializim adaptiv** i (eta1, eta2): çdo gjeometri gjeneron kurbën e plotë kompromisesh
- **Zgjedhje optimale** e 100 pikave (DP mbi hypervolume)

## Skedarët
| Skedar | Përshkrim |
|---|---|
| `fast_qkd.py` | Vlerësuesi i shpejtë i vektorizuar |
| `opt_qkd.py` | Optimizuesi MOEA/D |
| `check_submission.py` | Verifikuesi zyrtar |
| `submission.json` | Zgjidhja finale (100 vektorë) |
| `notebooks/` | Notebook Kaggle me të gjitha hapat |

## Ekzekutimi
Notebook-u në `notebooks/` ekzekutohet direkt në Kaggle me dataset `spoc2data`.
