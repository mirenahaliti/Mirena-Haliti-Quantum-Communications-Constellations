"""Mixed-variable differential evolution with a cost-budget Pareto archive."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

REF = np.array([1.2, 1.4])
SEED = [1.3, .01, 1., 0., 100., 2.5, .05, 1., 0., 100.,
        6, 4, 1, 6, 4, 1, 0, 10, 20, 30]
BUDGETS = [.025, .06, .12, .25, .5, 1.0, 1.35]


def pareto(rows):
    """Keep nondominated, feasible points contributing to official HV."""
    eligible = [r for r in rows if np.all(np.isfinite(r['f']))
                and max(r['f'][2:]) <= 0 and np.all(np.array(r['f'][:2]) < REF)]
    front, best = [], float('inf')
    for r in sorted(eligible, key=lambda r: (r['f'][0], r['f'][1])):
        if r['f'][1] < best:
            front.append(r)
            best = r['f'][1]
    return front


def hv(rows):
    total, previous = 0., REF[1]
    for r in pareto(rows):
        a, b = r['f'][:2]
        total += (REF[0] - a) * (previous - b)
        previous = b
    return total * 10000


def limit_front(rows, limit=100):
    rows = pareto(rows)
    while len(rows) > limit:
        # Exclusive contribution of each point in a sorted two-objective front.
        losses = [( (rows[i+1]['f'][0] if i+1 < len(rows) else REF[0]) - r['f'][0])
                  * ((rows[i-1]['f'][1] if i else REF[1]) - r['f'][1])
                  for i, r in enumerate(rows)]
        rows.pop(int(np.argmin(losses)))
    return rows


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def export(rows, out):
    rows = limit_front(rows)
    if not rows:
        print('No feasible point inside the reference rectangle; no submission produced.')
        return
    atomic_json(out / 'submission.json', [{'decisionVector': [r['x'] for r in rows],
        'problem': 'quantum-communications-constellations',
        'challenge': 'spoc-2-quantum-communications-constellations'}])
    with (out / 'pareto.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['J1', 'J2', 'constraint1', 'constraint2'] + [f'x{i}' for i in range(20)])
        w.writerows([r['f'] + r['x'] for r in rows])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    obj = np.array([r['f'][:2] for r in rows])
    plt.figure(figsize=(7,5))
    plt.plot(obj[:,0], obj[:,1], 'o-', markersize=3, label='Pareto archive')
    plt.scatter([REF[0]], [REF[1]], marker='x', label='ESA reference')
    plt.xlabel('J1: Communication cost'); plt.ylabel('J2: Infrastructure cost')
    plt.title(f'Local hypervolume = {hv(rows):.2f}'); plt.legend(); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(out / 'pareto.png', dpi=160); plt.close()
    print(f'Exported {len(rows)} vectors; local score = {hv(rows):.6f}')


def run(evals, random_seed, out):
    from constellations_udp import constellation_udp
    udp = constellation_udp()
    lo, hi = map(lambda a: np.array(a, dtype=float), udp.get_bounds())
    if len(lo) != 20 or np.any(hi <= lo):
        raise ValueError('Unexpected UDP bounds')
    low, high = lo.copy(), hi.copy()
    eta = [4,9]
    low[eta], high[eta] = np.log(lo[eta]), np.log(hi[eta])
    rng = np.random.default_rng(random_seed)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'archive.json'
    archive, cache = [], {}
    count, attempted = 0, 0
    start = time.perf_counter()

    def encode(x):
        v = np.array(x, dtype=float); v[eta] = np.log(v[eta])
        return np.clip((v-low)/(high-low), 0, 1)

    def decode(z):
        x = low + np.clip(z,0,1)*(high-low)
        x[eta] = np.exp(x[eta]); x = np.clip(x,lo,hi)
        x[10:] = np.rint(x[10:])
        # Distinct rover indices. Official UDP checks actual surface distances.
        used = set()
        for k in range(16,20):
            v = int(x[k])
            if v in used:
                v = int(rng.choice([j for j in range(int(lo[k]),int(hi[k])+1) if j not in used]))
            x[k] = v; used.add(v)
        return [float(v) for v in x[:10]] + [int(v) for v in x[10:]]

    def evaluate(x):
        nonlocal archive, count, attempted
        key = tuple(x)
        if key in cache:
            return cache[key]
        attempted += 1
        f = np.asarray(udp.fitness(x), dtype=float).reshape(-1)
        if len(f) != 4:
            raise ValueError(f'Expected 4 fitness values, got {len(f)}')
        count += 1
        if not np.all(np.isfinite(f)):
            f = np.array([1e9,1e9,1e9,1e9])
        row = {'x': x, 'f': f.tolist()}; cache[key] = row
        archive = pareto(archive + [row])
        if count % 25 == 0:
            atomic_json(checkpoint, archive)
            print(f'EVAL={count} | PARETO={len(archive)} | HV={hv(archive):.4f} | {time.perf_counter()-start:.1f}s', flush=True)
        return row

    def merit(row, budget):
        j1,j2,c1,c2 = row['f']
        return j1 + 10*max(0.,j2-budget) + 10*(max(0.,c1)/3000 + max(0.,c2)/50)

    # Revalidate previously stored decision vectors, not their cached scores.
    if checkpoint.exists():
        old = json.loads(checkpoint.read_text())
        for row in old:
            evaluate(decode(encode(row['x'])))
        print('Restored and revalidated archive:', len(archive), flush=True)
    base = evaluate(SEED.copy())
    print('Seed fitness:', base['f'], '| HV:', hv([base]), flush=True)
    begin = count
    targets = np.repeat(BUDGETS, 4)
    size = len(targets)
    population, values = [], []
    for i, budget in enumerate(targets):
        z = encode(SEED)
        if archive:
            z = encode(min(archive, key=lambda r: merit(r,budget))['x'])
        if i % 4 != 0:
            z += rng.normal(0,.12,20)
            z[16:] = encode(SEED)[16:]
        # Seed diverse hardware-cost levels using the known seed geometry.
        if i % 4 == 1:
            z[eta] = rng.uniform(.25,.95,2)
        x = decode(z)
        population.append(encode(x)); values.append(evaluate(x))
    population = np.array(population)
    steps = 0
    # Budget is for fresh search, excluding resume revalidation and the seed.
    while count - begin < evals and steps < max(100, evals*10):
        i = steps % size; steps += 1
        b = targets[i]
        idx = rng.choice([j for j in range(size) if j != i], 3, replace=False)
        a, d, e = population[idx]
        if archive and rng.random() < .65:
            a = encode(min(archive, key=lambda r: merit(r,b))['x'])
        if rng.random() < .25:
            # Local refinement of a few coordinates, including integers.
            trial = a.copy(); k = rng.choice(20, rng.integers(1,5), replace=False)
            trial[k] += rng.normal(0,.09,len(k))
        else:
            mutant = a + rng.uniform(.35,.9)*(d-e)
            mask = rng.random(20) < .75; mask[rng.integers(20)] = True
            trial = np.where(mask,mutant,population[i])
        if rng.random() < .08:
            trial[rng.integers(20)] = rng.random()
        x = decode(trial); row = evaluate(x)
        if merit(row,b) <= merit(values[i],b):
            population[i] = encode(x); values[i] = row
    atomic_json(checkpoint, archive)
    export(archive, out)
    print('Official UDP evaluations:', count, '| Search evaluations:', count-begin, '| seconds:', round(time.perf_counter()-start,2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--evals',type=int,default=200)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,default=Path('results'))
    args = p.parse_args()
    run(max(28,args.evals),args.seed,args.out)
