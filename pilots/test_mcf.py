"""Correctness: mcf.solve_graph_lap vs SciPy LAP on the Dijkstra matrix, random strongly connected digraphs,
several alpha; also checks dual feasibility (u_i + v_j <= c_ij with u=-pi(o), v=pi(t)) and zero duality gap."""
import os, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcf
fails = 0; runs = 0
for seed in range(300):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 200)); m = int(n * rng.uniform(1.5, 4))
    # ring guarantees strong connectivity, plus random arcs; integer weights incl. ties
    src = np.r_[np.arange(n), rng.integers(0, n, m)]; dst = np.r_[(np.arange(n) + 1) % n, rng.integers(0, n, m)]
    keep = src != dst; src, dst = src[keep], dst[keep]
    w = rng.integers(1, int(rng.choice([3, 20, 1000])), len(src))
    A = csr_matrix((w.astype(float), (src, dst)), shape=(n, n))   # duplicates summed; use the matrix's arcs below
    A.sum_duplicates(); c = A.tocoo()
    G = (n,) + mcf.build_csr(n, c.row.astype(np.int64), c.col.astype(np.int64), c.data.astype(np.int64))
    N = int(rng.integers(1, n // 2 + 1)); nodes = rng.choice(n, 2 * N, replace=False); o, d = nodes[:N], nodes[N:]
    C = dijkstra(A, directed=True, indices=o)[:, d]
    ri, ci = linear_sum_assignment(C); opt = C[ri, ci].sum()
    for a in (0.0, 0.3, 1.0):
        runs += 1
        dest, pi, st = mcf.solve_graph_lap(G, o, d, a)
        col = {int(x): j for j, x in enumerate(d)}
        perm = np.array([col[int(x)] for x in dest])
        u = -pi[o].astype(float); v = pi[d].astype(float)
        ok = (sorted(perm) == list(range(N)) and abs(C[np.arange(N), perm].sum() - opt) < 1e-9
              and st["flow_cost"] == opt and (u[:, None] + v[None, :] <= C + 1e-9).all() and abs(u.sum() + v.sum() - opt) < 1e-9)
        if not ok:
            fails += 1; print("FAIL seed", seed, "alpha", a, n, N, opt, st)
print(f"{runs - fails}/{runs} passed")
