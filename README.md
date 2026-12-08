# Quantum Communications Constellations — ESA SPOC-2

Multi-objective optimization of Walker satellite constellations for quantum key distribution.

## Algorithm

Adaptive multi-operator evolutionary optimizer combining:
- **BiteOpt** (hv_local, epsilon_orbit, restart modes) — hypervolume-guided local search
- **MO-DE** — multi-objective differential evolution  
- **Rover swap** — constellation topology perturbation
- **Numba JIT** acceleration (~22x speedup)

Operators are selected adaptively based on hypervolume gain per evaluation.

## Results

**Best Score (ESA Hypervolume): -6315.19**  
Pareto front: 100 solutions, 2 objectives (coverage vs quantum link quality)

## Environment

```bash
conda env create -f environment.yml
conda activate spoc2env
```

## Files

| File | Description |
|------|-------------|
| `optimize_adaptive.py` | Main optimization algorithm |
| `constellations_udp.py` | ESA problem definition (UDP) |
| `environment.yml` | Conda environment |
| `notebooks/` | Kaggle notebook |
