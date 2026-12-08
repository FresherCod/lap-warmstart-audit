"""Quick check (2026-11-29): does lap's ARR slowdown vs SciPy repeat across the 8 OSM city boxes? N=2048, 3 matrices per city."""
import sys, time, numpy as np
sys.path.insert(0, '.')
import citymat as CM, lapnb as B, lap
from scipy.optimize import linear_sum_assignment as lsa
B.solve_jv(np.random.default_rng(0).random((32, 32)), 0)
for c in CM.cities():
    g = CM.load_city(c); rng = np.random.default_rng(7000); R = []
    for k in range(3):
        C = CM.city_matrix(g, 2048, rng)
        t = time.perf_counter(); r, cc = lsa(C); ts = time.perf_counter() - t; opt = C[r, cc].sum()
        t = time.perf_counter(); cost, x, y = lap.lapjv(C, extend_cost=False); tl = time.perf_counter() - t
        t = time.perf_counter(); col = B.solve_jv(C, 0)[0]; tn = time.perf_counter() - t
        assert abs(cost - opt) <= 1e-9 * opt and abs(C[np.arange(2048), col].sum() - opt) <= 1e-9 * opt
        R.append((ts, tl, tn))
    R = np.array(R)
    print(c, "scipy %.3f lap %.3f crrt_noarr %.3f | lap/scipy gm %.2f  noarr/scipy gm %.2f" % (
        np.median(R[:, 0]), np.median(R[:, 1]), np.median(R[:, 2]),
        np.exp(np.log(R[:, 1] / R[:, 0]).mean()), np.exp(np.log(R[:, 2] / R[:, 0]).mean())), flush=True)
