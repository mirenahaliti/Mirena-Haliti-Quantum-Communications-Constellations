import sys, os, json
import numpy as np
sys.path.insert(0, os.getcwd())
from constellations_udp import constellation_udp
REF = (1.2, 1.4)
def hv2d(F):
    F = sorted([f for f in F if f[0] < REF[0] and f[1] < REF[1]])
    hv, prev = 0.0, REF[1]
    for x, y in F:
        if y < prev:
            hv += (REF[0] - x) * (prev - y); prev = y
    return hv
udp = constellation_udp(); lb, ub = udp.get_bounds()
d = json.load(open(sys.argv[1]))[0]
X = d["decisionVector"]; assert 1 <= len(X) <= 100
F, bad = [], 0
for x in X:
    assert all(lb[i] <= x[i] <= ub[i] for i in range(20))
    assert all(float(x[i]).is_integer() for i in range(10, 20))
    f = udp.fitness(x)
    if f[2] <= 0 and f[3] <= 0: F.append((f[0], f[1]))
    else: bad += 1
print(f"vectors={len(X)} feasible={len(F)} infeasible={bad}")
print(f"OFFICIAL ESA SCORE = {-hv2d(F) * 10000:.6f}")
