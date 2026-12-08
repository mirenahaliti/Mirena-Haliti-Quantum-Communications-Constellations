"""Analysis of a submission: official objectives, speed/accuracy of fast_qkd, plots.

Run from the repository root, with constellations_udp.py in the current folder
and rovers.txt in data/spoc2/constellations/ (see README):

    python analyze.py submission.json --log notebooks/spoc2_main.ipynb

Writes to results/: objectives.csv, benchmark.txt, pareto_front.png and,
when a run log is given, convergence.png.
"""
import sys, os, json, re, csv, time, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, str(Path(__file__).resolve().parent))
REF = (1.2, 1.4)
BLUE, INK, INK2, GRID = '#257de0', '#191919', '#666666', '#e6e6e6'


def evaluate(X, out):
    from constellations_udp import constellation_udp
    from fast_qkd import FastQKD, esa_score
    udp = constellation_udp()
    fq = FastQKD(udp)
    rows, t_off, t_prep, t_eta = [], [], [], []
    for i, x in enumerate(X):
        t = time.perf_counter(); f = udp.fitness(x); t_off.append(time.perf_counter() - t)
        g = list(x[0:4]) + list(x[5:9]) + list(x[10:16])
        t = time.perf_counter(); geo = fq.prepare(g); t_prep.append(time.perf_counter() - t)
        t = time.perf_counter()
        c = fq.rover_costs(geo, x[4], x[9]); fq.best_rovers(c)
        t_eta.append(time.perf_counter() - t)
        rows.append(dict(i=i, f1=f[0], f2=f[1], rover_constraint=f[2], sat_constraint=f[3],
                         f1_fast=float(np.mean(c[np.array(x[16:20], int)]) / 34.0),
                         n_sat1=x[10] * x[11], n_sat2=x[13] * x[14], eta1=x[4], eta2=x[9]))
    with open(out / 'objectives.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    feas = [r for r in rows if r['rover_constraint'] <= 0 and r['sat_constraint'] <= 0]
    T_off, T_prep, T_eta = np.mean(t_off), np.mean(t_prep), np.mean(t_eta)
    k = 91   # (eta1, eta2) samples per geometry in opt_qkd: 7x7 grid + ~42 local
    txt = '\n'.join([
        f'vectors: {len(rows)}, feasible: {len(feas)}',
        f'official score: {esa_score([(r["f1"], r["f2"]) for r in feas]):.6f}',
        f'max |f1_official - f1_fast|: {max(abs(r["f1"] - r["f1_fast"]) for r in rows):.3e}',
        f'udp.fitness (official), mean per call: {T_off * 1e3:.1f} ms',
        f'fast_qkd.prepare (geometry), mean:     {T_prep * 1e3:.1f} ms',
        f'fast_qkd eta + best 4 rovers, mean:    {T_eta * 1e3:.1f} ms',
        f'speed-up, one new (geometry, eta):     {T_off / (T_prep + T_eta):.1f}x',
        f'speed-up, one geometry with {k} etas:  {k * T_off / (T_prep + k * T_eta):.1f}x '
        f'(the official udp would also need a separate search over rover sets)',
    ])
    (out / 'benchmark.txt').write_text(txt + '\n')
    print(txt)
    return rows


def style(plt):
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                         'grid.linewidth': 0.8})


def plot_front(rows, out, score):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; style(plt)
    F = np.array([[r['f1'], r['f2']] for r in rows]); F = F[np.argsort(F[:, 0])]
    sx, sy = [F[0, 0]], [REF[1]]
    for i in range(len(F)):
        sx += [F[i, 0], F[i + 1, 0] if i + 1 < len(F) else REF[0]]; sy += [F[i, 1], F[i, 1]]
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=160)
    ax.fill_between(np.r_[sx, REF[0]], np.r_[sy, F[-1, 1]], REF[1], color=BLUE, alpha=0.12, lw=0,
                    label='Hypervolume (zona e dominuar)')
    ax.plot(sx, sy, color=BLUE, lw=1.2)
    ax.scatter(F[:, 0], F[:, 1], s=14, color=BLUE, edgecolor='white', linewidth=0.6, zorder=3,
               label=f'{len(F)} zgjidhjet e dorëzuara')
    ax.scatter([REF[0]], [REF[1]], marker='x', s=50, color=INK, zorder=4)
    ax.annotate('pika referuese (1.2, 1.4)', REF, xytext=(-10, 0), textcoords='offset points',
                ha='right', va='center', color=INK2, fontsize=9)
    ax.set_xlabel('f1: kostoja mesatare e komunikimit (normalizuar)')
    ax.set_ylabel('f2: kostoja e infrastrukturës (normalizuar)')
    ax.set_title(f'Fronti Pareto i zgjidhjes finale (score zyrtar {score:.2f})', loc='left',
                 color=INK, fontsize=11)
    ax.set_xlim(min(0.7, F[0, 0] - 0.02), 1.22); ax.set_ylim(-0.03, 1.45)
    ax.legend(frameon=False, loc='center right', fontsize=9)
    fig.tight_layout(); fig.savefig(out / 'pareto_front.png'); plt.close(fig)


def plot_convergence(log_path, out, score):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; style(plt)
    raw = Path(log_path).read_text()
    if log_path.endswith('.ipynb'):
        nb = json.loads(raw)
        raw = ''.join(''.join(o.get('text', '')) for c in nb['cells'] for o in c.get('outputs', []))
    pts = re.findall(r'\[\s*([\d.]+) min\] geoms=\d+ archive=\d+ fast-score\(all\)=(-?[\d.]+)', raw)
    if not pts:
        print('no progress lines found in', log_path); return
    t = np.array([float(a) for a, _ in pts]); hv = -np.array([float(b) for _, b in pts])
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    ax.plot(t, hv, color=BLUE, lw=2)
    ax.axhline(-score, color=INK2, lw=1, ls='--')
    ax.text(t[0] + 1, -score + 4, f'score final zyrtar: {-score:.2f} (100 pikat më të mira)',
            color=INK2, fontsize=9)
    ax.annotate(f'{hv[-1]:.1f} pas {t[-1]:.0f} min\n(të gjitha pikat e arkivit)', (t[-1], hv[-1]),
                xytext=(-150, -45), textcoords='offset points', color=INK, fontsize=9,
                arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    ax.set_xlabel('Koha (minuta)')
    ax.set_ylabel('Hypervolume × 10⁴  (= −score)')
    ax.set_title('Konvergjenca e algoritmit evolutiv', loc='left', color=INK, fontsize=11)
    ax.set_ylim(hv.min() - 15, max(hv.max(), -score) + 15)
    fig.tight_layout(); fig.savefig(out / 'convergence.png'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('submission')
    ap.add_argument('--log', help='run log (.txt) or the Kaggle notebook (.ipynb) with outputs')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    X = json.load(open(a.submission))[0]['decisionVector']
    rows = evaluate(X, out)
    from fast_qkd import esa_score
    feas = [r for r in rows if r['rover_constraint'] <= 0 and r['sat_constraint'] <= 0]
    score = esa_score([(r['f1'], r['f2']) for r in feas])
    plot_front(feas, out, score)
    if a.log:
        plot_convergence(a.log, out, score)
    print('written to', out.resolve())


if __name__ == '__main__':
    main()
