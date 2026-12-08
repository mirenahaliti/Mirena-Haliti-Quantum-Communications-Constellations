"""Fast vectorised re-implementation of the SpOC-2 constellation fitness.
Geometry is computed once, then many (eta1, eta2) pairs are cheap; the best
feasible 4-rover set is chosen exactly. Matches udp.fitness to ~1e-10."""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from sgp4.api import Satrec, SatrecArray, WGS72

NO_PATH = 1e4
NF1 = 34.0
NF2 = 100000.0


class FastQKD:
    def __init__(self, udp):
        self.udp = udp
        self.n_ep = udp.n_epochs
        self.jds, self.frs = udp.jds, udp.frs
        self.pos_m = np.asarray(udp.pos_m)
        self.n_m = self.pos_m.shape[0]
        self.R = udp.R_p
        self.LOS = udp.LOS
        self.eps_z = udp.eps_z
        lam, phi = udp.lambdas, udp.phis
        self.n_cand = len(lam)
        t = (self.jds - self.jds[0]) * 24 * 3600
        pr = np.zeros((self.n_cand, self.n_ep, 3))
        for k, tt in enumerate(t):
            pr[:, k, 0] = self.R * np.cos(lam) * np.cos(phi + udp.w_p * tt)
            pr[:, k, 1] = self.R * np.cos(lam) * np.sin(phi + udp.w_p * tt)
            pr[:, k, 2] = self.R * np.sin(lam)
        self.pos_r = pr
        # rover-rover distance exactly as get_rover_constraint computes it
        p = np.zeros((self.n_cand, 3))
        p[:, 0] = np.sin(lam) * np.cos(phi)
        p[:, 1] = np.cos(lam) * np.cos(phi)
        p[:, 2] = np.sin(phi)
        ip = p @ p.T
        ang = np.where(ip > 1, 0.0, np.where(ip < -1, np.pi, np.arccos(np.clip(ip, -1, 1))))
        drr = self.R * ang
        np.fill_diagonal(drr, np.inf)
        self.rover_ok = drr >= udp._min_rover_dist + 1.0   # 1 km safety margin

    def walker_pos(self, S, P, F, a, e, incl, w):
        u = self.udp
        mean_motion = np.sqrt(398600441800000.0 / a ** 3 / 6378137.0 ** 3)
        sats = []
        for i in range(P):
            for j in range(S):
                s = Satrec()
                s.sgp4init(WGS72, 'i', j + i * S, u._t0 - u.ep_ref.mjd2000, 0.0, 0.0, 0.0,
                           e, w, incl, 2 * np.pi / P / S * F * i + 2. * np.pi / S * j,
                           mean_motion * 60, 2. * np.pi / P * i)
                sats.append(s)
        err, pos, _ = SatrecArray(sats).sgp4(self.jds, self.frs)
        if not np.all(err == 0):
            return None
        return pos

    @staticmethod
    def _pair_terms(Pi, Pj):
        dv = Pj - Pi
        d = np.linalg.norm(dv, axis=-1)
        n1 = np.linalg.norm(Pi, axis=-1)
        n1b = np.broadcast_to(n1, d.shape)
        safe = np.where(d < 1e-6, 1.0, d)
        h1 = np.sum(Pi * dv, axis=-1) / safe
        arg = n1b ** 2 - h1 ** 2
        los = np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0)), 0.0)
        los = np.where(d < 1e-6, n1b, los)
        cosz = np.where(d < 1e-6, 0.0, np.sum(dv * Pi, axis=-1) / (safe * n1b))
        return los, cosz, d

    def prepare(self, g):
        """g = [a1,e1,i1,w1, a2,e2,i2,w2, S1,P1,F1, S2,P2,F2]"""
        a1, e1, i1, w1, a2, e2, i2, w2 = [float(v) for v in g[:8]]
        S1, P1, F1, S2, P2, F2 = [int(round(v)) for v in g[8:14]]
        p1 = self.walker_pos(S1, P1, F1, a1, e1, i1, w1)
        p2 = self.walker_pos(S2, P2, F2, a2, e2, i2, w2)
        if p1 is None or p2 is None:
            return None
        N1, N2 = S1 * P1, S2 * P2
        core = np.concatenate([p1, p2, self.pos_m])
        Nc = core.shape[0]
        lowJ = np.minimum.outer(np.arange(Nc), np.arange(Nc))
        e1mask = lowJ < N1
        rmask = np.arange(Nc) < N1
        eps = []
        dmin = np.inf
        low = np.tril(np.ones((Nc, Nc), bool), -1)
        for ep in range(1, self.n_ep):
            P = core[:, ep, :]
            los, cosz, d = self._pair_terms(P[:, None, :], P[None, :, :])
            cond = ((los >= self.LOS) | (cosz > 0)) & low
            if cond.any():
                dmin = min(dmin, d[cond].min())
            cond = cond | cond.T
            base = np.where(cond, 2 * np.log(np.maximum(d, 1e-300)), np.nan)
            Pr = self.pos_r[:, ep, :]
            losr, coszr, dr = self._pair_terms(Pr[None, :, :], P[:, None, :])
            okr = ((losr >= self.LOS) | (coszr > 0)) & (coszr >= self.eps_z)
            zen = 1.0 / np.sin(np.pi / 2 - np.arccos(np.clip(coszr, -1, 1)))
            baser = np.where(okr, 2 * np.log(np.maximum(dr, 1e-300)), np.nan)
            zenr = np.where(okr, zen, np.nan)
            eps.append((base, baser, zenr))
        return dict(N1=N1, N2=N2, Nc=Nc, e1mask=e1mask, rmask=rmask, eps=eps,
                    dmin=dmin, g=np.array([a1, e1, i1, w1, a2, e2, i2, w2,
                                           S1, P1, F1, S2, P2, F2], float))

    def rover_costs(self, geo, eta1, eta2):
        le1, le2 = np.log(eta1), np.log(eta2)
        Nc, n_m = geo['Nc'], self.n_m
        src = np.arange(Nc - n_m, Nc)
        tot = np.zeros(self.n_cand)
        ltab = np.where(geo['e1mask'], le1, le2)
        lr = np.where(geo['rmask'], le1, le2)[:, None]
        for base, baser, zenr in geo['eps']:
            W = base - ltab
            W = np.where(W < 0, 1e3, W)
            W = np.nan_to_num(W, nan=0.0)
            dist = dijkstra(W, directed=False, indices=src)
            Wr = baser - lr
            Wr = np.where(Wr < 0, 1e3, Wr) + zenr
            Wr = np.nan_to_num(Wr, nan=np.inf)
            c = np.min(dist[:, :, None] + Wr[None, :, :], axis=1)
            c = np.where(np.isfinite(c), c, NO_PATH)
            tot += c.sum(axis=0)
        return tot / (len(geo['eps']) * n_m)

    def best_rovers(self, cost):
        order = np.argsort(cost)
        cs = cost[order]
        ok = self.rover_ok[np.ix_(order, order)]
        best = [np.inf, None]
        n = len(order)

        def rec(chosen, start, s):
            k = len(chosen)
            if k == 4:
                if s < best[0]:
                    best[0], best[1] = s, list(chosen)
                return
            for t in range(start, n - (3 - k)):
                if s + cs[t] * (4 - k) >= best[0]:
                    break
                if all(ok[t, c] for c in chosen):
                    chosen.append(t)
                    rec(chosen, t + 1, s + cs[t])
                    chosen.pop()
        rec([], 0, 0.0)
        if best[1] is None:
            return None, np.inf
        return [int(order[t]) for t in best[1]], best[0] / 4.0

    def eval_eta(self, geo, eta1, eta2):
        c = self.rover_costs(geo, eta1, eta2)
        rov, f = self.best_rovers(c)
        f2 = (eta1 * geo['N1'] + eta2 * geo['N2']) / NF2
        return f / NF1, f2, rov


REF = (1.2, 1.4)   # official reference point


def nondominated(F):
    F = np.asarray(F)
    if len(F) == 0:
        return np.array([], int)
    o = np.lexsort((F[:, 1], F[:, 0]))
    keep, best2 = [], np.inf
    for i in o:
        if F[i, 1] < best2:
            keep.append(i)
            best2 = F[i, 1]
    return np.array(keep, int)


def hv2d(F, ref=REF):
    F = np.asarray(F, float)
    if len(F) == 0:
        return 0.0
    F = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    if len(F) == 0:
        return 0.0
    F = F[nondominated(F)]
    F = F[np.argsort(F[:, 0])]
    hv, prev = 0.0, ref[1]
    for x, y in F:
        hv += (ref[0] - x) * (prev - y)
        prev = y
    return hv


def esa_score(F):
    return -hv2d(F) * 10000


def best_subset(F, k=100, ref=REF):
    """Optimal k-subset maximising 2-D hypervolume (exact DP)."""
    F = np.asarray(F, float)
    idx = np.where((F[:, 0] < ref[0]) & (F[:, 1] < ref[1]))[0]
    nd = idx[nondominated(F[idx])]
    nd = nd[np.argsort(F[nd, 0])]
    n = len(nd)
    if n <= k:
        return list(nd)
    x = F[nd, 0]
    y = F[nd, 1]
    NEG = -1.0
    dp = np.full((k + 1, n), NEG)
    par = np.full((k + 1, n), -1, int)
    dp[1] = (ref[0] - x) * (ref[1] - y)
    tri = np.tril(np.ones((n, n), bool), -1)
    for j in range(2, k + 1):
        prev = dp[j - 1]
        A = prev[None, :] + (ref[0] - x)[:, None] * y[None, :]
        A = np.where(tri & (prev[None, :] > NEG), A, -np.inf)
        p = np.argmax(A, axis=1)
        v = A[np.arange(n), p]
        ok = np.isfinite(v)
        dp[j, ok] = v[ok] - (ref[0] - x[ok]) * y[ok]
        par[j, ok] = p[ok]
    last = int(np.argmax(dp[k]))
    sel, j = [], k
    while last >= 0 and j >= 1:
        sel.append(nd[last])
        last = par[j, last]
        j -= 1
    return sel[::-1]


# ---- patch: thin very large fronts before the exact DP (memory/time safe)
_best_subset_exact = best_subset


def best_subset(F, k=100, ref=REF, max_n=1500):
    F = np.asarray(F, float)
    idx = np.where((F[:, 0] < ref[0]) & (F[:, 1] < ref[1]))[0]
    nd = idx[nondominated(F[idx])]
    nd = nd[np.argsort(F[nd, 0])]
    while len(nd) > max_n:
        x, y = F[nd, 0], F[nd, 1]
        xn = np.r_[x[1:], ref[0]]
        yp = np.r_[ref[1], y[:-1]]
        contrib = (xn - x) * (yp - y)
        n_drop = min(len(nd) - max_n, max(1, len(nd) // 5))
        nd = np.delete(nd, np.argsort(contrib)[:n_drop])
    sub = _best_subset_exact(F[nd], k, ref)
    return [int(nd[i]) for i in sub]
