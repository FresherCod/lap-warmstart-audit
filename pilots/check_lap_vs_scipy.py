"""Re-run of the inline lap-vs-scipy timing check (2026-11-29). Run with python -I from pilots/."""
import sys, time, numpy as np
sys.path.insert(0, '.')
import lap, scipy
from scipy.optimize import linear_sum_assignment as lsa
import pilotA1 as P
print('numpy', np.__version__, 'scipy', scipy.__version__, 'lap', lap.__version__)
hcm = P.load_hcm_graph()
for n in (1000, 2000):
    for d in ('dense', 'block', 'geom', 'hcm'):
        rng = np.random.default_rng(900 + n); ts = []; tl = []
        for k in range(5):
            C = P.gen(d, n, rng, hcm)
            t = time.perf_counter(); r, c = lsa(C); ts.append(time.perf_counter() - t); o1 = C[r, c].sum()
            t = time.perf_counter(); cost, x, y = lap.lapjv(C, extend_cost=False); tl.append(time.perf_counter() - t)
            assert abs(cost - o1) <= 1e-9 * max(1, abs(o1))
        q = np.array(tl) / np.array(ts)
        print(n, d, 'scipy %.4f lap %.4f lap/scipy median %.2f max %.2f' % (np.median(ts), np.median(tl), np.median(q), q.max()))
