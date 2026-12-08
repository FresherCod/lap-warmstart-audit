"""LAP solver core for pilot A1 (numpy, CPU).

Shortest augmenting path (SAP) as in Crouse 2016 / SciPy rectangular_lsap.cpp, accepting any
feasible initial duals (u, v) (reduced cost C - u - v >= 0) and a partial assignment on tight edges.
JV initialisation (column reduction + reduction transfer + augmenting row reduction) follows the
structure of the `lap` library's lapjv.cpp (ccrrt_dense, carr_dense). Work is counted, not timed:
  scans     = columns fixed in SAP Dijkstra (each costs one length-N reduced-cost row)
  arr_evals = rows evaluated in ARR (each costs one length-N row)
  seed_passes = full O(N^2) passes spent by the seeding method
"""
import numpy as np

INF = np.inf


class Work:
    def __init__(self):
        self.scans = 0
        self.arr_evals = 0
        self.seed_passes = 0.0
        self.n_aug = 0
        self.greedy_assigned = 0

    def total_sap(self):
        return self.scans + self.arr_evals

    def total_all(self, n):
        return self.scans + self.arr_evals + self.seed_passes * n


def sap(C, u, v, col4row, row4col, w):
    n = C.shape[0]
    for cur in np.flatnonzero(col4row < 0):
        shortest = np.full(n, INF)
        path = np.full(n, -1, dtype=np.int64)
        remaining = np.ones(n, dtype=bool)
        SR = []
        SC = np.zeros(n, dtype=bool)
        min_val = 0.0
        i = cur
        sink = -1
        while sink < 0:
            SR.append(i)
            r = min_val + C[i] - u[i] - v
            upd = remaining & (r < shortest)
            shortest[upd] = r[upd]
            path[upd] = i
            w.scans += 1
            cand = np.where(remaining, shortest, INF)
            lowest = cand.min()
            if not np.isfinite(lowest):
                raise RuntimeError("infeasible")
            ties = np.flatnonzero(cand == lowest)
            free_t = ties[row4col[ties] < 0]
            j = int(free_t[0]) if free_t.size else int(ties[0])
            min_val = lowest
            SC[j] = True
            remaining[j] = False
            if row4col[j] < 0:
                sink = j
            else:
                i = int(row4col[j])
        u[cur] += min_val
        for i2 in SR[1:]:
            u[i2] += min_val - shortest[col4row[i2]]
        v[SC] -= min_val - shortest[SC]
        j = sink
        while True:
            i2 = int(path[j])
            row4col[j] = i2
            col4row[i2], j = j, int(col4row[i2])
            if i2 == cur:
                break
        w.n_aug += 1
    return u, v, col4row, row4col


def ccrrt(C):
    """Column reduction + reduction transfer (lap: ccrrt_dense). Returns v, x(col4row), y(row4col), free."""
    n = C.shape[0]
    y = np.argmin(C, axis=0).astype(np.int64)
    v = C[y, np.arange(n)].copy()
    x = np.full(n, -1, dtype=np.int64)
    unique = np.ones(n, dtype=bool)
    for j in range(n - 1, -1, -1):
        i = y[j]
        if x[i] < 0:
            x[i] = j
        else:
            unique[i] = False
            y[j] = -1
    free = []
    for i in range(n):
        if x[i] < 0:
            free.append(i)
        elif unique[i] and n > 1:
            j = x[i]
            red = C[i] - v
            red[j] = INF
            v[j] -= red.min()
    return v, x, y, free


def carr(C, free, x, y, v, w):
    """Augmenting row reduction (lap: carr_dense). Modifies x, y, v; returns new free list."""
    n = C.shape[0]
    free = list(free)
    n_free = len(free)
    current = 0
    new_free = 0
    rr_cnt = 0
    while current < n_free:
        rr_cnt += 1
        free_i = free[current]
        current += 1
        red = C[free_i] - v
        w.arr_evals += 1
        j1 = int(np.argmin(red)); v1 = red[j1]
        if n >= 2:
            red[j1] = INF
            j2 = int(np.argmin(red)); v2 = red[j2]
        else:
            j2, v2 = -1, INF
        i0 = int(y[j1])
        v1_new = v[j1] - (v2 - v1)
        v1_lowers = v1_new < v[j1]
        if rr_cnt < current * n:
            if v1_lowers:
                v[j1] = v1_new
            elif i0 >= 0 and j2 >= 0:
                j1 = j2
                i0 = int(y[j2])
            if i0 >= 0:
                if v1_lowers:
                    current -= 1
                    free[current] = i0
                else:
                    if new_free < len(free):
                        free[new_free] = i0
                    else:
                        free.append(i0)
                    new_free += 1
        else:
            if i0 >= 0:
                if new_free < len(free):
                    free[new_free] = i0
                else:
                    free.append(i0)
                new_free += 1
        x[free_i] = j1
        y[j1] = free_i
    return free[:new_free]


def finish_from_v(C, y, v, w):
    """Build (u, v, col4row, row4col) from column duals v and row4col y, then run SAP."""
    n = C.shape[0]
    row4col = y.copy()
    col4row = np.full(n, -1, dtype=np.int64)
    a = np.flatnonzero(row4col >= 0)
    col4row[row4col[a]] = a
    u = (C - v[None, :]).min(axis=1)
    # safety: assigned edges must be tight (they are, by the JV invariant); drop any that are not
    asg = np.flatnonzero(col4row >= 0)
    red = C[asg, col4row[asg]] - u[asg] - v[col4row[asg]]
    bad = asg[red > 1e-9 * max(1.0, np.abs(C).max())]
    for i in bad:
        row4col[col4row[i]] = -1
        col4row[i] = -1
    w.greedy_assigned = int((col4row >= 0).sum())
    return sap(C, u, v.copy(), col4row, row4col, w)


def solve_jv(C, w, arr_rounds=2):
    v, x, y, free = ccrrt(C)
    for _ in range(arr_rounds):
        if not free:
            break
        free = carr(C, free, x, y, v, w)
    return finish_from_v(C, y, v, w)


def solve_zero(C, w):
    n = C.shape[0]
    shift = min(0.0, C.min())
    u = np.full(n, shift); v = np.zeros(n)
    return sap(C, u, v, np.full(n, -1, dtype=np.int64), np.full(n, -1, dtype=np.int64), w)


def min_trick(C, uhat):
    return (C - uhat[:, None]).min(axis=0)


def greedy_tight(C, u, v, tol):
    n = C.shape[0]
    R = C - u[:, None] - v[None, :]
    tight = R <= tol
    col4row = np.full(n, -1, dtype=np.int64)
    row4col = np.full(n, -1, dtype=np.int64)
    colfree = np.ones(n, dtype=bool)
    for i in range(n):
        js = np.flatnonzero(tight[i] & colfree)
        if js.size:
            j = int(js[0]); col4row[i] = j; row4col[j] = i; colfree[j] = False
    return col4row, row4col, float(tight.sum()) / n


def solve_seeded(C, uhat, w, arr_rounds=0):
    """Min-Trick seed -> greedy matching on tight edges -> optional ARR -> SAP."""
    n = C.shape[0]
    tol = 1e-12 * max(1.0, np.abs(C).max())
    v = min_trick(C, uhat)
    u = uhat.astype(float).copy()
    w.seed_passes += 1  # Min-Trick
    col4row, row4col, rho = greedy_tight(C, u, v, tol)
    w.seed_passes += 1  # tight-edge greedy pass
    if arr_rounds > 0:
        x = col4row.copy(); y = row4col.copy()
        free = list(np.flatnonzero(col4row < 0))
        for _ in range(arr_rounds):
            if not free:
                break
            free = carr(C, free, x, y, v, w)
        out = finish_from_v(C, y, v, w)
    else:
        w.greedy_assigned = int((col4row >= 0).sum())
        out = sap(C, u, v, col4row, row4col, w)
    return out, rho


def sinkhorn_u(C, eps, K, w):
    """Log-domain Sinkhorn with uniform marginals; returns row potentials f (up to a constant)."""
    n = C.shape[0]
    f = np.zeros(n); g = np.zeros(n)
    for _ in range(K):
        M = (g[None, :] - C) / eps
        m = M.max(axis=1)
        f = -eps * (m + np.log(np.exp(M - m[:, None]).sum(axis=1)))
        M = (f[:, None] - C) / eps
        m = M.max(axis=0)
        g = -eps * (m + np.log(np.exp(M - m[None, :]).sum(axis=0)))
    w.seed_passes += 2 * K
    return f


def cost_of(C, col4row):
    return float(C[np.arange(C.shape[0]), col4row].sum())
