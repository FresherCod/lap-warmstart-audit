import sys, time, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from scipy.optimize import linear_sum_assignment as lsa
import lapnb as B, lapcore as L
rng = np.random.default_rng(1); bad = 0
def chk(C, c4r, u, v, name):
    global bad
    r, c = lsa(C); opt = C[r, c].sum(); got = C[np.arange(len(c4r)), c4r].sum()
    red = C - u[:, None] - v[None, :]; sc = max(1, np.abs(C).max())
    if abs(got-opt) > 1e-9*max(1, abs(opt)) or red.min() < -1e-8*sc or len(set(c4r.tolist())) != len(c4r) or np.abs(red[np.arange(len(c4r)), c4r]).max() > 1e-7*sc:
        bad += 1; print("FAIL", name, C.shape, got, opt)
for t in range(400):
    n = int(rng.integers(1, 50)); k = t % 4
    C = [rng.random((n, n)), rng.integers(0, 5, (n, n)).astype(float), rng.integers(0, 100, (n, n)).astype(float), rng.normal(size=(n, n))][k]
    C = np.ascontiguousarray(C)
    c4r, u, v, _ = B.solve_zero(C); chk(C, c4r, u, v, "zero")
    c4r, u, v, _ = B.solve_jv(C); chk(C, c4r, u, v, "jv")
    c4r, u, v, _ = B.solve_jv(C, 0); chk(C, c4r, u, v, "jv0")
    for uh in (C.min(1), rng.normal(size=n), B.sinkhorn_seed(C, 0.5, 3)):
        for a in (0, 2):
            c4r, u, v, _ = B.solve_seeded(C, uh, a); chk(C, c4r, u, v, "seed%d" % a)
print("failures", bad)
# agreement of work counts with numpy reference at N=1000
C = np.random.default_rng(5).random((1000, 1000))
w = L.Work(); L.solve_jv(C, w); _, _, _, s = B.solve_jv(C); print("jv arr_evals numpy", w.arr_evals, "numba", s["arr_evals"], "scans", w.scans, s["scans"])
w = L.Work(); L.solve_zero(C, w); _, _, _, s = B.solve_zero(C); print("zero scans numpy", w.scans, "numba", s["scans"])
f1 = L.sinkhorn_u(C, 0.002, 3, L.Work()); f2 = B.sinkhorn_nb(C, 0.002, 3); print("sinkhorn max diff", np.abs(f1-f2).max())
