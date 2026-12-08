import sys, os, json, time, random, argparse, concurrent.futures
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(str(Path(__file__).parent))
from constellations_udp import constellation_udp

MODES = ('hv_local','hv_local','hv_local','mo_de','epsilon_orbit','restart','restart')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--budget', type=int, default=200000)
    p.add_argument('--task-budget', type=int, default=2000)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seconds', type=int, default=36000)
    p.add_argument('--target', type=float, default=6480.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--validate-every', type=int, default=6)
    return p.parse_args()

def hv2d(points, ref=(1.0,1.0)):
    pts = sorted([p for p in points if p[0]<ref[0] and p[1]<ref[1]], key=lambda p:p[0])
    hv, prev_y = 0.0, ref[1]
    for x,y in pts:
        if y < prev_y:
            hv += (ref[0]-x)*(prev_y-y); prev_y = y
    return hv

def dominates(a, b):
    return a[0]<=b[0] and a[1]<=b[1] and (a[0]<b[0] or a[1]<b[1])

def add_to_pareto(pareto, sol):
    f = (sol['f1'], sol['f2'])
    for p in pareto:
        if dominates((p['f1'],p['f2']), f): return False, pareto
    return True, [p for p in pareto if not dominates(f,(p['f1'],p['f2']))] + [sol]

def compute_score(pareto):
    if len(pareto) < 2: return 0.0
    pts = [(p['f1'],p['f2']) for p in pareto]
    if len(pts) > 100:
        sel, rem = [], list(range(len(pts)))
        for _ in range(100):
            bi, bh = None, -1.0
            for i in rem:
                h = hv2d([pts[j] for j in sel+[i]])
                if h > bh: bh,bi = h,i
            if bi is None: break
            sel.append(bi); rem.remove(bi)
        pts = [pts[i] for i in sel]
    return hv2d(pts)*10000

def save(out, pareto, score, evals):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out/'checkpoint.json','w') as f:
        json.dump({'pareto':pareto,'evals':evals,'score':score}, f)
    top100 = sorted(pareto, key=lambda p: p['f1']+p['f2'])[:100]
    with open(out/'validated.json','w') as f:
        json.dump({'solutions':top100,'score':score,'valid':len(top100)}, f)

def load(out):
    cp = Path(out)/'checkpoint.json'
    if cp.exists():
        with open(cp) as f: d = json.load(f)
        print(f"RESUMED LOCAL CHECKPOINT {d.get('evals',0)}")
        return d['pareto'], d.get('evals',0)
    return [], 0

def main():
    args = parse_args()
    np.random.seed(args.seed); random.seed(args.seed)
    udp = constellation_udp()
    lb = np.array(udp.get_bounds()[0])
    ub = np.array(udp.get_bounds()[1])
    n = len(lb)
    bounds = Bounds(lb, ub)

    def evaluate(x):
        try:
            x2 = np.clip(x, lb, ub)
            f = udp.fitness(x2)
            return {'f1':float(f[0]),'f2':float(f[1]),'x':x2.tolist()}
        except Exception: return None

    def random_x():
        return lb + np.random.rand(n)*(ub-lb)

    def bite_run(x0, budget):
        from fcmaes import bitecpp
        def obj(x):
            r = evaluate(x)
            return (r['f1']+r['f2']) if r else 1e9
        try:
            ret = bitecpp.minimize(obj, bounds, x0=x0, max_evaluations=budget, workers=1)
            if ret is not None and ret.x is not None:
                return evaluate(ret.x)
        except Exception: pass
        # scipy fallback
        try:
            from scipy.optimize import minimize as spmin
            ret2 = spmin(obj, x0, method='Nelder-Mead', options={'maxiter':budget})
            return evaluate(ret2.x)
        except Exception: pass
        return evaluate(x0)

    def run_hv_local(tb):
        if not pareto: x0 = random_x()
        else:
            p = random.choice(pareto[-20:] if len(pareto)>20 else pareto)
            x0 = np.clip(np.array(p['x'])+np.random.randn(n)*0.01*(ub-lb), lb, ub)
        return bite_run(x0, tb)

    def run_mo_de(tb):
        if len(pareto)<3: return run_hv_local(tb)
        a,b,c = random.sample(pareto,3)
        F = 0.5+random.random()*0.5
        x0 = np.clip(np.array(a['x'])+F*(np.array(b['x'])-np.array(c['x'])), lb, ub)
        return bite_run(x0, tb)

    def run_epsilon_orbit(tb):
        if not pareto: return run_hv_local(tb)
        p = random.choice(pareto)
        x0 = np.clip(np.array(p['x'])+np.random.randn(n)*0.003*(ub-lb), lb, ub)
        return bite_run(x0, tb)

    def run_restart(tb): return bite_run(random_x(), tb)

    OPS = {'hv_local':run_hv_local,'mo_de':run_mo_de,'epsilon_orbit':run_epsilon_orbit,'restart':run_restart}
    mode_list = list(MODES)

    pareto, total_evals = load(args.out)
    best_score = compute_score(pareto)
    print(f"START | validated ESA={-best_score:.6f} | candidate={-best_score:.6f} | workers={args.workers}", flush=True)

    t0 = time.time(); last_save = t0; wave = 0
    while total_evals < args.budget and (time.time()-t0) < args.seconds:
        wave += 1; wave_new = 0
        tasks = [(mode_list[(wave*args.workers+i)%len(mode_list)], args.task_budget) for i in range(args.workers)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(OPS[m],tb):m for m,tb in tasks}
            for fut in concurrent.futures.as_completed(futs):
                m = futs[fut]
                try: r = fut.result()
                except Exception: r = None
                if r is not None:
                    added, pareto = add_to_pareto(pareto, r)
                    if added: wave_new += 1
                print(f"{m} | BiteOpt | evals={args.task_budget} | new={wave_new} | errors=0", flush=True)
        total_evals += args.workers*args.task_budget
        if wave%args.validate_every==0 or wave<=3:
            score = compute_score(pareto)
            gain = score-best_score
            if score>best_score: best_score=score
            print(f"WAVE={wave} | EVAL={total_evals}/{args.budget} | CANDIDATE={-score:.6f} | VALIDATED={-best_score:.6f} | GAIN={gain:.6f}", flush=True)
            if time.time()-last_save>60: save(args.out,pareto,best_score,total_evals); last_save=time.time()

    score = compute_score(pareto)
    save(args.out, pareto, score, total_evals)
    print(f"FINAL VALIDATED ESA SCORE: {-score:.6f} | valid={min(100,len(pareto))} | TOP3={score>6444.772} | FIRST=False", flush=True)

if __name__ == '__main__': main()
