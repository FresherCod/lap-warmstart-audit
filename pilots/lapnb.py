"""Compiled (numba, single-thread) LAP solvers with dual seeding, for wall-clock measurement.

Same algorithms as lapcore.py (numpy reference): SAP as in SciPy rectangular_lsap.cpp (Crouse 2016),
CR + RT (lap ccrrt_dense), ARR (lap carr_dense), Min-Trick seeding, greedy matching on tight edges,
log-domain Sinkhorn. All functions return work counters alongside the solution.
"""
import numpy as np
from numba import njit

INF = np.inf


@njit(cache=True)
def sap_nb(C, u, v, col4row, row4col):
    n = C.shape[0]
    scans = 0
    shortest = np.empty(n)
    path = np.empty(n, np.int64)
    remaining = np.empty(n, np.int64)
    SR = np.zeros(n, np.bool_)
    SC = np.zeros(n, np.bool_)
    for cur in range(n):
        if col4row[cur] >= 0:
            continue
        for j in range(n):
            shortest[j] = INF
            path[j] = -1
            remaining[j] = n - 1 - j
            SR[j] = False
            SC[j] = False
        num_rem = n
        min_val = 0.0
        i = cur
        sink = -1
        while sink == -1:
            index = -1
            lowest = INF
            SR[i] = True
            ui = u[i]
            for it in range(num_rem):
                j = remaining[it]
                r = min_val + C[i, j] - ui - v[j]
                if r < shortest[j]:
                    path[j] = i
                    shortest[j] = r
                if shortest[j] < lowest or (shortest[j] == lowest and row4col[j] == -1):
                    lowest = shortest[j]
                    index = it
            min_val = lowest
            if min_val == INF:
                return -1
            j = remaining[index]
            if row4col[j] == -1:
                sink = j
            else:
                i = row4col[j]
            SC[j] = True
            num_rem -= 1
            remaining[index] = remaining[num_rem]
            scans += 1
        u[cur] += min_val
        for i2 in range(n):
            if SR[i2] and i2 != cur:
                u[i2] += min_val - shortest[col4row[i2]]
        for j2 in range(n):
            if SC[j2]:
                v[j2] -= min_val - shortest[j2]
        j = sink
        while True:
            i2 = path[j]
            row4col[j] = i2
            tmp = col4row[i2]
            col4row[i2] = j
            j = tmp
            if i2 == cur:
                break
    return scans


@njit(cache=True)
def ccrrt_nb(C, v, x, y):
    """Column reduction + reduction transfer. Fills v, x (col4row), y (row4col); returns free rows."""
    n = C.shape[0]
    for j in range(n):
        v[j] = INF
        y[j] = -1
    for i in range(n):
        x[i] = -1
        for j in range(n):
            c = C[i, j]
            if c < v[j]:
                v[j] = c
                y[j] = i
    unique = np.ones(n, np.bool_)
    for j in range(n - 1, -1, -1):
        i = y[j]
        if x[i] < 0:
            x[i] = j
        else:
            unique[i] = False
            y[j] = -1
    free = np.empty(n, np.int64)
    nf = 0
    for i in range(n):
        if x[i] < 0:
            free[nf] = i
            nf += 1
        elif unique[i] and n > 1:
            j = x[i]
            mn = INF
            for j2 in range(n):
                if j2 != j:
                    c = C[i, j2] - v[j2]
                    if c < mn:
                        mn = c
            v[j] -= mn
    return free[:nf].copy()


@njit(cache=True)
def carr_nb(C, free, x, y, v):
    """Augmenting row reduction (lap carr_dense). Returns (new free rows, row evaluations)."""
    n = C.shape[0]
    fr = np.empty(max(len(free), 1) + n, np.int64)
    n_free = len(free)
    for k in range(n_free):
        fr[k] = free[k]
    current = 0
    new_free = 0
    rr_cnt = 0
    evals = 0
    while current < n_free:
        rr_cnt += 1
        free_i = fr[current]
        current += 1
        evals += 1
        j1 = 0
        v1 = C[free_i, 0] - v[0]
        j2 = -1
        v2 = INF
        for j in range(1, n):
            c = C[free_i, j] - v[j]
            if c < v2:
                if c >= v1:
                    v2 = c
                    j2 = j
                else:
                    v2 = v1
                    v1 = c
                    j2 = j1
                    j1 = j
        i0 = y[j1]
        v1_new = v[j1] - (v2 - v1)
        v1_lowers = v1_new < v[j1]
        if rr_cnt < current * n:
            if v1_lowers:
                v[j1] = v1_new
            elif i0 >= 0 and j2 >= 0:
                j1 = j2
                i0 = y[j2]
            if i0 >= 0:
                if v1_lowers:
                    current -= 1
                    fr[current] = i0
                else:
                    fr[new_free] = i0
                    new_free += 1
        else:
            if i0 >= 0:
                fr[new_free] = i0
                new_free += 1
        x[free_i] = j1
        y[j1] = free_i
    return fr[:new_free].copy(), evals


@njit(cache=True)
def from_v_nb(C, y, v, tol):
    """Row duals u_i = min_j (C_ij - v_j); keep only assignments on tight edges."""
    n = C.shape[0]
    u = np.empty(n)
    col4row = -np.ones(n, np.int64)
    row4col = -np.ones(n, np.int64)
    for i in range(n):
        m = INF
        for j in range(n):
            c = C[i, j] - v[j]
            if c < m:
                m = c
        u[i] = m
    for j in range(n):
        i = y[j]
        if i >= 0 and C[i, j] - u[i] - v[j] <= tol and col4row[i] < 0:
            col4row[i] = j
            row4col[j] = i
    return u, col4row, row4col


@njit(cache=True)
def min_trick_nb(C, uhat):
    n = C.shape[0]
    v = np.full(n, INF)
    for i in range(n):
        ui = uhat[i]
        for j in range(n):
            c = C[i, j] - ui
            if c < v[j]:
                v[j] = c
    return v


@njit(cache=True)
def greedy_tight_nb(C, u, v, tol):
    n = C.shape[0]
    col4row = -np.ones(n, np.int64)
    row4col = -np.ones(n, np.int64)
    ntight = 0
    for i in range(n):
        for j in range(n):
            if C[i, j] - u[i] - v[j] <= tol:
                ntight += 1
                if col4row[i] < 0 and row4col[j] < 0:
                    col4row[i] = j
                    row4col[j] = i
    return col4row, row4col, ntight / n


@njit(cache=True)
def sinkhorn_nb(C, eps, K):
    n = C.shape[0]
    f = np.zeros(n)
    g = np.zeros(n)
    cm = np.empty(n)
    cs = np.empty(n)
    for _ in range(K):
        for i in range(n):
            m = -INF
            for j in range(n):
                a = (g[j] - C[i, j]) / eps
                if a > m:
                    m = a
            s = 0.0
            for j in range(n):
                s += np.exp((g[j] - C[i, j]) / eps - m)
            f[i] = -eps * (m + np.log(s))
        for j in range(n):
            cm[j] = -INF
            cs[j] = 0.0
        for i in range(n):
            for j in range(n):
                a = (f[i] - C[i, j]) / eps
                if a > cm[j]:
                    cm[j] = a
        for i in range(n):
            for j in range(n):
                cs[j] += np.exp((f[i] - C[i, j]) / eps - cm[j])
        for j in range(n):
            g[j] = -eps * (cm[j] + np.log(cs[j]))
    return f


@njit(cache=True)
def eps_scale_nb(C, k):
    """Mean over rows of (k-th smallest - smallest), via partial selection per row."""
    n = C.shape[0]
    k = min(k, n)
    tot = 0.0
    buf = np.empty(k)
    for i in range(n):
        for t in range(k):
            buf[t] = INF
        for j in range(n):
            c = C[i, j]
            if c < buf[k - 1]:
                t = k - 1
                while t > 0 and buf[t - 1] > c:
                    buf[t] = buf[t - 1]
                    t -= 1
                buf[t] = c
        tot += buf[k - 1] - buf[0]
    s = tot / n
    return s if s > 0 else 1.0


# ---------------- python-level drivers (return solution + counters) ----------------
def _tol(C):
    return 1e-12 * max(1.0, float(np.abs(C).max()))


def solve_zero(C):
    n = C.shape[0]
    u = np.full(n, min(0.0, float(C.min()))); v = np.zeros(n)
    c4r = -np.ones(n, np.int64); r4c = -np.ones(n, np.int64)
    scans = sap_nb(C, u, v, c4r, r4c)
    return c4r, u, v, {"scans": scans, "arr_evals": 0, "greedy": 0}


def solve_jv(C, arr_rounds=2):
    n = C.shape[0]
    v = np.empty(n); x = np.empty(n, np.int64); y = np.empty(n, np.int64)
    free = ccrrt_nb(C, v, x, y)
    ev = 0
    for _ in range(arr_rounds):
        if len(free) == 0:
            break
        free, e = carr_nb(C, free, x, y, v); ev += e
    u, c4r, r4c = from_v_nb(C, y, v, _tol(C))
    g = int((c4r >= 0).sum())
    scans = sap_nb(C, u, v, c4r, r4c)
    return c4r, u, v, {"scans": scans, "arr_evals": ev, "greedy": g}


def solve_seeded(C, uhat, arr_rounds=0):
    tol = _tol(C)
    v = min_trick_nb(C, uhat)
    u = uhat.astype(np.float64).copy()
    c4r, r4c, rho = greedy_tight_nb(C, u, v, tol)
    ev = 0
    if arr_rounds > 0:
        x = c4r.copy(); y = r4c.copy()
        free = np.flatnonzero(c4r < 0).astype(np.int64)
        for _ in range(arr_rounds):
            if len(free) == 0:
                break
            free, e = carr_nb(C, free, x, y, v); ev += e
        u, c4r, r4c = from_v_nb(C, y, v, tol)
    g = int((c4r >= 0).sum())
    scans = sap_nb(C, u, v, c4r, r4c)
    return c4r, u, v, {"scans": scans, "arr_evals": ev, "greedy": g, "rho": rho}


def sinkhorn_seed(C, alpha, K, k=16):
    return sinkhorn_nb(C, alpha * eps_scale_nb(C, k), K)


def rowmin_seed(C):
    return C.min(axis=1)
