import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from scipy.optimize import linear_sum_assignment
import lapcore as L
rng = np.random.default_rng(0); bad = 0
def check(C, out, name):
    global bad
    u, v, c4r, r4c = out
    r, c = linear_sum_assignment(C); opt = C[r, c].sum()
    got = L.cost_of(C, c4r)
    red = C - u[:, None] - v[None, :]
    ok = abs(got-opt) <= 1e-9*max(1,abs(opt)) and red.min() > -1e-8*max(1,np.abs(C).max()) and len(set(c4r)) == C.shape[0]
    cs = np.abs(red[np.arange(len(c4r)), c4r]).max()
    if not ok or cs > 1e-7*max(1,np.abs(C).max()):
        bad += 1; print("FAIL", name, got, opt, red.min(), cs)
for t in range(300):
    n = int(rng.integers(1, 40)); kind = t % 4
    if kind == 0: C = rng.random((n, n))
    elif kind == 1: C = rng.integers(0, 5, (n, n)).astype(float)   # many ties
    elif kind == 2: C = rng.integers(0, 100, (n, n)).astype(float)
    else: C = rng.normal(size=(n, n))
    check(C, L.solve_zero(C, L.Work()), "zero")
    check(C, L.solve_jv(C, L.Work()), "jv")
    check(C, L.solve_jv(C, L.Work(), arr_rounds=0), "jv0")
    for uh in [C.min(1), rng.normal(size=n), np.zeros(n)]:
        out, rho = L.solve_seeded(C, uh, L.Work()); check(C, out, "seed")
        out, rho = L.solve_seeded(C, uh, L.Work(), arr_rounds=2); check(C, out, "seedarr")
    w = L.Work(); f = L.sinkhorn_u(C, 0.1, 5, w); out, _ = L.solve_seeded(C, f, w); check(C, out, "sink")
print("failures", bad)
