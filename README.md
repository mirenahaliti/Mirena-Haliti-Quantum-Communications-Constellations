# Quantum Communications Constellations – ESA SpOC-2

Zgjidhje për sfidën [ESA SpOC-2: Quantum Communications Constellations](https://optimize.esa.int/challenge/spoc-2-quantum-communications-constellations/About), projekt në lëndën **Dizajn i Algoritmeve**.

**Autori:** Mirena Haliti

## Rezultati

| Versioni | Score ESA | Vektorë të vlefshëm |
|---|---|---|
| Fillestar (BiteOpt) | -6312.61 | 100/100 |
| **Final (kërkim evolutiv me breza të f2)** | **-6328.12** | **100/100** |

Vendi i 5-të në leaderboard-in e sfidës. Score-i është verifikuar me kodin zyrtar të ESA-s (`check_submission.py`).

Grafikët: [fronti Pareto](results/pareto_front.png) dhe [konvergjenca](results/convergence.png).

## Problemi

Projektohen dy konstelacione Walker dhe zgjidhen 4 rover-a nga 100 pozicione, për të minimizuar dy objektiva:
- **f1**: kostoja mesatare e rrugës më të shkurtër (Dijkstra) nga 7 anije-amë te 4 rover-at, mbi 10 epoka në 10 vjet;
- **f2**: kostoja e infrastrukturës, `(η1·S1·P1 + η2·S2·P2) / 1e5`.

Kufizimet: rover-at ≥ 3000 km larg njëri-tjetrit, nyjet që komunikojnë ≥ 50 km larg. Dorëzohen deri në 100 vektorë dhe vlerësohen me hypervolume ndaj pikës referuese (1.2, 1.4).

## Algoritmi

Problemi ndahet në tri nivele me kosto të ndryshme:

1. **Gjeometria** (a, e, i, w, S, P, F): algoritëm evolutiv me dekompozim në 24 breza të f2 (ε-constraint, i ngjashëm me MOEA/D). Secili brez minimizon f1 me kusht f2 ≤ ε_k dhe mban 4 gjeometri elite.
2. **Cilësia η1, η2**: mostrim adaptiv (rrjetë 7×7 + mostra lokale), pa rillogaritur gjeometrinë.
3. **Rover-at**: zgjidhen **saktësisht** me branch & bound, sepse f1 ndahet si shumë e kostove të rover-ave.

Në fund, 100 pikat me hypervolume maksimal zgjidhen **saktësisht** me programim dinamik O(k·n²), dhe secila verifikohet me `udp.fitness` zyrtar.

Vlerësuesi i vektorizuar `fast_qkd.py` jep të njëjtin f1 si kodi zyrtar (gabimi ≤ 3.3e-16). Është rreth **18× më i shpejtë** për një vlerësim të vetëm dhe rreth **46× më i shpejtë** për një gjeometri me 91 çifte η (`results/benchmark.txt`).

Përshkrimi i plotë, pseudokodi, analiza e kompleksitetit dhe eksperimentet janë te raporti **[Raporti.docx](Raporti.docx)**.

## Skedarët

| Skedar | Përshkrim |
|---|---|
| `fast_qkd.py` | Vlerësuesi i vektorizuar, zgjedhja e rover-ave (B&B), hypervolume dhe DP për 100 pika |
| `opt_qkd.py` | Optimizuesi evolutiv |
| `check_submission.py` | Verifikim me UDP-në zyrtare të ESA-s |
| `analyze.py` | Objektivat, krahasimi i shpejtësisë dhe grafikët te `results/` |
| `submission.json` | Zgjidhja finale (100 vektorë, score -6328.12) |
| `notebooks/spoc2_main.ipynb` | Notebook-u i Kaggle-it me ekzekutimin zyrtar |
| `results/` | `pareto_front.png`, `convergence.png`, `objectives.csv`, `benchmark.txt` |
| `Raporti.docx` | Raporti i projektit (Word) |
| `environment.yml` | Mjedisi conda |

## Instalimi

`pykep 2.6.4` gjendet vetëm në conda-forge. Me pip instalohet pykep 3.x, i cili nuk punon me kodin e ESA-s.

```bash
conda env create -f environment.yml
conda activate spoc2
```

## Të dhënat

Kodi zyrtar i ESA-s nuk përfshihet në këtë repo. Shkarkoje nga [esa/SpOC2](https://github.com/esa/SpOC2), dosja `Quantum Communications Constellations/`:

```
constellations_udp.py                      ← në rrënjë të repo-s
data/spoc2/constellations/rovers.txt       ← nga data/rovers.txt
```

## Ekzekutimi

**Në Kaggle:** hap `notebooks/spoc2_main.ipynb`, shto dataset-in `spoc2data` (me `constellations_udp.py` dhe `rovers.txt`) dhe ekzekuto të gjitha qelizat (~110 min në 4 CPU).

**Lokalisht:**

```bash
# optimizimi (90 min kërkim + 15 min rafinim)
python opt_qkd.py --out RESULTS_seed1 --minutes 90 --refine-minutes 15 --seed 1

# verifikimi me kodin zyrtar
python check_submission.py submission.json

# grafikët dhe krahasimi i shpejtësisë
python analyze.py submission.json --log notebooks/spoc2_main.ipynb
```

Seed-i fiks e bën kërkimin të përsëritshëm, por për shkak të buxhetit kohor dhe paralelizmit dy ekzekutime nuk janë identike bit për bit.

## Burimet

Problemi, të dhënat dhe funksioni zyrtar i vlerësimit janë nga ESA Advanced Concepts Team ([esa/SpOC2](https://github.com/esa/SpOC2)).
