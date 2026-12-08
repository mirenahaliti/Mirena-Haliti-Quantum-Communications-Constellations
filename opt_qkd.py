"""MOEA/D-style geometry search for SpOC-2 Quantum Constellations.
Outer: evolution over geometry g=[a1,e1,i1,w1,a2,e2,i2,w2,S1,P1,F1,S2,P2,F2].
Inner: adaptive (eta1,eta2) sampling + exact best rover set (fast_qkd).
f2 axis split in bands with their own elites; final dense eta refinement,
official udp check and optimal 100-point hypervolume subset."""
import sys, os, json, time, argparse, random
from pathlib import Path
import numpy as np
import multiprocessing as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DMIN_MARGIN = 50.5          # collision constraint d_min >= 50 km (+0.5 margin)
_fq = None


def _init_worker(udp_dir, seed):
    global _fq
    os.chdir(udp_dir)
    sys.path.insert(0, udp_dir)
    # each worker gets its own seed derived from --seed (worker 1, 2, ...), so a
    # run is repeatable instead of depending on pid and wall-clock time
    wid = mp.current_process()._identity[0] if mp.current_process()._identity else 0
    np.random.seed((seed * 1000003 + wid * 7919) % 2**32)
    from constellations_udp import constellation_udp
    from fast_qkd import FastQKD
    _fq = FastQKD(constellation_udp())


def eval_geometry(args):
    g, etas = args
    try:
        geo = _fq.prepare(g)
    except Exception:
        return None
    if geo is None:
        return None
    if geo['dmin'] < DMIN_MARGIN:
        return geo['g'], geo['dmin'], []
    if etas is None:
        # adaptive: coarse 7x7 grid, then jitter around this geometry's own front
        gg = np.logspace(0, 3, 7)
        out = _eval_list(geo, [(a, b) for a in gg for b in gg])
        if out:
            from fast_qkd import nondominated
            F = np.array([[o[0], o[1]] for o in out])
            L = np.log10(np.array([[out[i][2], out[i][3]] for i in nondominated(F)]))
            n_per = max(2, 42 // len(L))
            J = np.repeat(L, n_per, axis=0) + np.random.randn(len(L) * n_per, 2) * 0.08
            out += _eval_list(geo, [tuple(e) for e in 10 ** np.clip(J, 0, 3)])
        return geo['g'], geo['dmin'], out
    return geo['g'], geo['dmin'], _eval_list(geo, etas)


def _eval_list(geo, etas):
    out = []
    for e1, e2 in etas:
        if (e1 * geo['N1'] + e2 * geo['N2']) / 1e5 >= 1.4:
            continue
        f1, f2, rov = _fq.eval_eta(geo, e1, e2)
        if rov is None or f1 >= 1.2:
            continue
        out.append((f1, f2, e1, e2, rov))
    return out


def official_check(x):
    try:
        return [float(v) for v in _fq.udp.fitness(x)]
    except Exception:
        return None


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--udp-dir', default=str(HERE))
    p.add_argument('--minutes', type=float, default=60)
    p.add_argument('--refine-minutes', type=float, default=10)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    p.add_argument('--bands', type=int, default=24)
    p.add_argument('--elite', type=int, default=4)
    p.add_argument('--init', nargs='*', default=[])
    return p.parse_args()


def load_previous(paths):
    xs = []
    for pth in paths:
        try:
            d = json.load(open(pth))
        except Exception as e:
            print('cannot read', pth, e); continue
        if isinstance(d, list) and d and 'decisionVector' in d[0]:
            xs += d[0]['decisionVector']
        elif isinstance(d, dict):
            for key in ('solutions', 'pareto', 'archive'):
                for s in d.get(key, []):
                    xs.append(s['x'] if isinstance(s, dict) else s)
    print(f'loaded {len(xs)} previous decision vectors')
    return xs


def fix_x(x, lb, ub):
    x = list(np.clip(np.asarray(x, float), lb, ub))
    return [float(v) for v in x[:10]] + [int(round(v)) for v in x[10:]]


class Search:
    def __init__(self, args, lb, ub):
        self.args = args
        self.glb = np.r_[lb[0:4], lb[5:9], lb[10:16]].astype(float)
        self.gub = np.r_[ub[0:4], ub[5:9], ub[10:16]].astype(float)
        self.levels = np.geomspace(0.002, 1.4, args.bands)
        self.elite = [[] for _ in range(args.bands)]
        self.archive = []
        self.n_eval = 0

    def rand_g(self):
        g = self.glb + np.random.rand(14) * (self.gub - self.glb)
        g[8:] = np.round(g[8:])
        return g

    def mutate(self, g):
        c = g.copy()
        span = self.gub - self.glb
        r = np.random.rand()
        if r < 0.75:
            scale = 10 ** np.random.uniform(-3.5, -0.7)
            m = np.random.rand(8) < max(1.5 / 8, np.random.rand())
            if not m.any():
                m[np.random.randint(8)] = True
            c[:8] += m * np.random.randn(8) * scale * span[:8]
        if r >= 0.6 or np.random.rand() < 0.15:
            c[8 + np.random.randint(6)] += np.random.choice([-1, 1])
        for k in (3, 7):
            c[k] = c[k] % (2 * np.pi)
        c = np.clip(c, self.glb, self.gub)
        c[8:] = np.round(c[8:])
        return c

    def crossover(self, a, b):
        m = np.random.rand(14) < 0.5
        if np.random.rand() < 0.7:
            m[:] = False
            m[np.r_[0:4, 8:11]] = np.random.rand() < 0.5
            m[np.r_[4:8, 11:14]] = not m[0]
        c = np.where(m, a, b)
        return self.mutate(c) if np.random.rand() < 0.5 else c

    def update(self, res):
        if res is None:
            return
        g, dmin, pts = res
        self.n_eval += 1
        if not pts:
            return
        s = np.full(len(self.levels), np.inf)
        for f1, f2, *_ in pts:
            s = np.where(f2 <= self.levels, np.minimum(s, f1), s)
        for k, sk in enumerate(s):
            if not np.isfinite(sk):
                continue
            E = self.elite[k]
            if any(np.allclose(g, e[1]) for e in E):
                continue
            if len(E) < self.args.elite or sk < E[-1][0]:
                E.append((sk, g))
                E.sort(key=lambda t: t[0])
                del E[self.args.elite:]
        for f1, f2, e1, e2, rov in pts:
            self.archive.append((f1, f2, [*g[0:4], e1, *g[4:8], e2, *[int(v) for v in g[8:14]], *rov]))

    def prune_archive(self):
        from fast_qkd import nondominated
        if self.archive:
            keep = nondominated(np.array([[a[0], a[1]] for a in self.archive]))
            self.archive = [self.archive[i] for i in keep]

    def child(self):
        K = len(self.levels)
        filled = [k for k in range(K) if self.elite[k]]
        if not filled or np.random.rand() < 0.05:
            return self.rand_g()
        k = random.choice(filled)
        E = self.elite[k]
        a = E[min(int(np.random.exponential(1.0)), len(E) - 1)][1]
        if np.random.rand() < 0.25:
            k2 = min(K - 1, max(0, k + np.random.randint(-2, 3)))
            if self.elite[k2]:
                return self.crossover(a, random.choice(self.elite[k2])[1])
        return self.mutate(a)


def main():
    args = parse()
    np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    udp_dir = str(Path(args.udp_dir).resolve())
    os.chdir(udp_dir); sys.path.insert(0, udp_dir)
    from constellations_udp import constellation_udp
    from fast_qkd import esa_score, best_subset
    udp = constellation_udp()
    lb, ub = [np.array(v, float) for v in udp.get_bounds()]
    S = Search(args, lb, ub)
    pool = mp.Pool(args.workers, initializer=_init_worker, initargs=(udp_dir, args.seed))

    # previous solutions: official re-check, then their geometries seed the search
    seen, prev = set(), []
    for x in (fix_x(x, lb, ub) for x in load_previous(args.init)):
        k = tuple(np.round(x, 10))
        if k not in seen:
            seen.add(k); prev.append(x)
    prev = prev[:3000]
    prev_ok = []
    if prev:
        for x, f in zip(prev, pool.map(official_check, prev)):
            if f and f[2] <= 0 and f[3] <= 0:
                prev_ok.append((f[0], f[1], x))
        print(f'previous: {len(prev_ok)}/{len(prev)} feasible, official score = '
              f'{esa_score([p[:2] for p in prev_ok]):.6f}', flush=True)
        jobs = [(np.r_[x[0:4], x[5:9], x[10:16]], None) for _, _, x in prev_ok]
        for r in pool.imap_unordered(eval_geometry, jobs):
            S.update(r)

    t0 = time.time(); last_log = last_save = t0
    batch = max(8, 4 * args.workers)
    while time.time() - t0 < args.minutes * 60:
        for r in pool.imap_unordered(eval_geometry, [(S.child(), None) for _ in range(batch)]):
            S.update(r)
        S.prune_archive()
        if time.time() - last_log > 60:
            print(f'[{(time.time()-t0)/60:6.1f} min] geoms={S.n_eval} archive={len(S.archive)} '
                  f'fast-score(all)={esa_score([a[:2] for a in S.archive]):.4f}', flush=True)
            last_log = time.time()
        if time.time() - last_save > 600:
            save_checkpoint(out, S); last_save = time.time()

    # dense eta refinement around the front
    print('refining eta around the front ...', flush=True)
    S.prune_archive()
    by_geo = {}
    for f1, f2, x in S.archive:
        g = np.r_[x[0:4], x[5:9], x[10:16]]
        by_geo.setdefault(tuple(np.round(g, 12)), [g, []])[1].append((x[4], x[9]))
    for E in S.elite:
        if E:
            by_geo.setdefault(tuple(np.round(E[0][1], 12)), [E[0][1], []])
    jobs = []
    for g, etas in by_geo.values():
        if etas:
            L = np.log10(np.array(etas))
            n_per = max(4, 600 // len(L))
            samp = np.repeat(L, n_per, axis=0) + np.random.randn(len(L) * n_per, 2) * \
                np.random.choice([0.01, 0.04, 0.12], size=(len(L) * n_per, 1))
        else:
            gg = np.linspace(0, 3, 20)
            samp = np.array([(a, b) for a in gg for b in gg])
        jobs.append((g, [tuple(e) for e in 10 ** np.clip(samp, 0, 3)]))
    t1 = time.time(); done = 0
    for r in pool.imap_unordered(eval_geometry, jobs):
        S.update(r); done += 1
        if time.time() - t1 > args.refine_minutes * 60:
            break
    S.prune_archive()
    print(f'refined {done}/{len(jobs)} geometries, archive={len(S.archive)}, '
          f'fast-score={esa_score([a[:2] for a in S.archive]):.4f}', flush=True)

    # optimal 100-subset, every chosen point confirmed with the OFFICIAL udp
    pts = [(a[0], a[1], fix_x(a[2], lb, ub)) for a in S.archive] + list(prev_ok)
    for it in range(5):
        sel = best_subset(np.array([[a[0], a[1]] for a in pts]), 100)
        checked = dict(zip(sel, pool.map(official_check, [pts[i][2] for i in sel])))
        bad = {i for i in sel if not (checked[i] and checked[i][2] <= 0 and checked[i][3] <= 0)}
        print(f'official check round {it}: {len(sel)-len(bad)}/{len(sel)} feasible', flush=True)
        if not bad:
            break
        pts = [p for i, p in enumerate(pts) if i not in bad]
    chosen = [(checked[i][0], checked[i][1], pts[i][2]) for i in sel
              if checked[i] and checked[i][2] <= 0 and checked[i][3] <= 0]
    score = esa_score([c[:2] for c in chosen])
    write_submission(out, chosen, score)
    save_checkpoint(out, S)
    pool.close()
    print(f'FINAL OFFICIAL ESA SCORE: {score:.6f} | n={len(chosen)}', flush=True)


def save_checkpoint(out, S):
    with open(out / 'archive.json', 'w') as f:
        json.dump({'archive': [{'f1': a[0], 'f2': a[1], 'x': list(map(float, a[2]))}
                               for a in S.archive]}, f)


def write_submission(out, chosen, score):
    sub = [{'decisionVector': [c[2] for c in chosen],
            'problem': 'quantum-communications-constellations',
            'challenge': 'spoc-2-quantum-communications-constellations'}]
    with open(out / 'submission.json', 'w') as f:
        json.dump(sub, f)
    with open(out / 'validated.json', 'w') as f:
        json.dump({'solutions': [{'f1': c[0], 'f2': c[1], 'x': c[2]} for c in chosen],
                   'score': score, 'valid': len(chosen)}, f)


if __name__ == '__main__':
    main()
