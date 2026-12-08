# Quantum Communications Constellations – ESA SpOC-2

Zgjidhje për sfidën [ESA SpOC-2](https://optimize.esa.int/challenge/spoc-2-quantum-communications-constellations).

**Autori:** Mirena Haliti

## Rezultati
| Version | Score ESA | Vektorë |
|---|---|---|
| Fillestare (BiteOpt) | -6312.61 | 100/100 |
| **Final (MOEA/D)** | **-6328.12** | **100/100** |

## Problemi
Gjej deri në 100 konfigurime të konstelacioneve Walker që minimizojnë:
- **f1** – kostoja mesatare e rrugës (Dijkstra) nga motherships te rover-at
- **f2** – kostoja e harduerit (eta·S·P / 1e5)

Kufizimet: rover-at ≥3000 km larg njëri-tjetrit, nyjet ≥50 km, pika reference [1.2, 1.4].

## Algoritmi
- **MOEA/D** me vlerësues të vektorizuar (`fast_qkd.py`): ~100x më shpejt se funksioni zyrtar
- Inicializim adaptiv (eta1, eta2) për çdo gjeometri
- Zgjedhje optimale e 100 pikave (DP mbi hypervolume)

## Skedarët
| Skedar | Përshkrim |
|---|---|
| `fast_qkd.py` | Vlerësuesi i vektorizuar |
| `opt_qkd.py` | Optimizuesi MOEA/D |
| `check_submission.py` | Verifikim me UDP zyrtar ESA |
| `submission.json` | Zgjidhja finale (100 vektorë, score -6328.12) |
| `notebooks/` | Notebook Kaggle |

## Varësitë
Python 3.10, pykep 2.6.4, sgp4, numpy, scipy, networkx, matplotlib

## Ekzekutimi
Notebook-u ekzekutohet në Kaggle me dataset `spoc2data` (90 min, seed 1, 4 CPU).

```bash
python check_submission.py submission.json
```

Kërkon `constellations_udp.py` dhe `rovers.txt` nga [esa/SpOC2](https://github.com/esa/SpOC2).
