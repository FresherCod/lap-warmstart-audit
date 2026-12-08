"""Exact LAP with shortest-path costs, solved on the sparse road graph as an uncapacitated transshipment
(unit supply at each origin, unit demand at each destination). Primal-dual: per phase, one multi-source Dijkstra
on reduced costs (stops at the first deficit node), a potential update, then a blocking flow by DFS on admissible
(zero reduced cost) residual arcs. Integer weights -> exact admissibility tests.
Returns flow, potentials pi (feasible: w(x,y) + pi[x] - pi[y] >= 0 on residual arcs) and the assignment
obtained by decomposing the flow into origin->destination paths."""
import numpy as np
from numba import njit

INF = np.int64(1) << 60


def build_csr(n, src, dst, w):
    """Forward CSR (edges sorted by tail) and reverse CSR (incoming edge ids per head)."""
    order = np.argsort(src, kind="stable")
    src, dst, w = src[order], dst[order], w[order]
    fptr = np.zeros(n + 1, np.int64); np.add.at(fptr, src + 1, 1); fptr = np.cumsum(fptr)
    rord = np.argsort(dst, kind="stable")
    rptr = np.zeros(n + 1, np.int64); np.add.at(rptr, dst + 1, 1); rptr = np.cumsum(rptr)
    return (fptr, dst.astype(np.int64), w.astype(np.int64), src.astype(np.int64),
            rptr, rord.astype(np.int64))


@njit(cache=True)
def _heap_push(hk, hv, size, k, v):
    i = size; hk[i] = k; hv[i] = v
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] <= hk[i]:
            break
        hk[p], hk[i] = hk[i], hk[p]; hv[p], hv[i] = hv[i], hv[p]; i = p
    return size + 1


@njit(cache=True)
def _heap_pop(hk, hv, size):
    k = hk[0]; v = hv[0]; size -= 1
    hk[0] = hk[size]; hv[0] = hv[size]; i = 0
    while True:
        l = 2 * i + 1
        if l >= size:
            break
        c = l
        if l + 1 < size and hk[l + 1] < hk[l]:
            c = l + 1
        if hk[i] <= hk[c]:
            break
        hk[c], hk[i] = hk[i], hk[c]; hv[c], hv[i] = hv[i], hv[c]; i = c
    return k, v, size


@njit(cache=True)
def primal_dual(n, fptr, head, w, tail, rptr, rid, excess, alpha):
    """excess: +1 origins, -1 destinations, 0 else (modified in place). Returns flow, pi, stats."""
    m = head.shape[0]
    flow = np.zeros(m, np.int64)
    pi = np.zeros(n, np.int64)
    dist = np.full(n, INF)
    done = np.zeros(n, np.bool_)
    touched = np.empty(n, np.int64)
    cap = 2 * m + n + 16
    hk = np.empty(cap, np.int64); hv = np.empty(cap, np.int64)
    cur_f = np.empty(n, np.int64); cur_r = np.empty(n, np.int64)
    dead = np.zeros(n, np.bool_); onst = np.zeros(n, np.bool_)
    stk = np.empty(n + 1, np.int64); arc = np.empty(n + 1, np.int64)  # arc: >=0 forward edge id, <0 reverse (-(e+1))
    remaining = 0
    for x in range(n):
        if excess[x] > 0:
            remaining += excess[x]
    phases = 0; settled_total = 0; aug = 0
    while remaining > 0:
        phases += 1
        # ---- multi-source Dijkstra on reduced costs, stop at first deficit node
        size = 0; nt = 0
        for x in range(n):
            if excess[x] > 0:
                dist[x] = 0; size = _heap_push(hk, hv, size, 0, x); touched[nt] = x; nt += 1
        D = INF
        q = max(1, int(remaining * alpha)); hit = 0; lastk = 0   # stop after q deficit nodes are settled (alpha=0: classic SSP)
        while size > 0:
            k, x, size = _heap_pop(hk, hv, size)
            if done[x] or k > dist[x]:
                continue
            done[x] = True; settled_total += 1; lastk = k
            if excess[x] < 0:
                hit += 1
                if hit >= q:
                    D = k
                    break
                # keep expanding through deficit nodes: skipping them would break dual feasibility
            px = pi[x]
            for e in range(fptr[x], fptr[x + 1]):
                y = head[e]
                if done[y]:
                    continue
                nd = k + w[e] + px - pi[y]
                if nd < dist[y]:
                    if dist[y] == INF:
                        touched[nt] = y; nt += 1
                    dist[y] = nd; size = _heap_push(hk, hv, size, nd, y)
            for j in range(rptr[x], rptr[x + 1]):
                e = rid[j]
                if flow[e] > 0:
                    y = tail[e]
                    if done[y]:
                        continue
                    nd = k - w[e] + px - pi[y]
                    if nd < dist[y]:
                        if dist[y] == INF:
                            touched[nt] = y; nt += 1
                        dist[y] = nd; size = _heap_push(hk, hv, size, nd, y)
        if D == INF:   # fewer than q deficits reachable: all reachable nodes settled
            D = lastk
        # ---- potential update: pi[v] -= (D - dist[v]) for settled v with dist < D  (others: +0, a common shift of D dropped)
        for t in range(nt):
            v = touched[t]
            if done[v] and dist[v] < D:
                pi[v] -= D - dist[v]
            dist[v] = INF; done[v] = False
        # pi is now feasible; admissible residual arcs have reduced cost 0.  rc(x->y fwd) = w + pi[x] - pi[y]
        # NOTE: with pi[v] -= (D - dist[v]) the reduced cost w + pi_x - pi_y of tree arcs becomes 0.
        # ---- blocking flow: DFS from each excess node over admissible arcs
        for x in range(n):
            cur_f[x] = fptr[x]; cur_r[x] = rptr[x]; dead[x] = False
        for s in range(n):
            while excess[s] > 0 and not dead[s]:
                top = 0; stk[0] = s; onst[s] = True; found = False
                while top >= 0:
                    x = stk[top]
                    if excess[x] < 0 and top > 0:
                        found = True
                        break
                    adv = False
                    while cur_f[x] < fptr[x + 1]:
                        e = cur_f[x]; y = head[e]
                        if (not dead[y]) and (not onst[y]) and w[e] + pi[x] - pi[y] == 0:
                            arc[top + 1] = e; top += 1; stk[top] = y; onst[y] = True; adv = True
                            break
                        cur_f[x] += 1
                    if adv:
                        continue
                    while cur_r[x] < rptr[x + 1]:
                        e = rid[cur_r[x]]; y = tail[e]
                        if flow[e] > 0 and (not dead[y]) and (not onst[y]) and -w[e] + pi[x] - pi[y] == 0:
                            arc[top + 1] = -(e + 1); top += 1; stk[top] = y; onst[y] = True; adv = True
                            break
                        cur_r[x] += 1
                    if adv:
                        continue
                    dead[x] = True; onst[x] = False; top -= 1
                    if top >= 0:
                        a = arc[top + 1]
                        if a >= 0:
                            cur_f[stk[top]] += 1
                        else:
                            cur_r[stk[top]] += 1
                if not found:
                    break
                t_ = stk[top]
                for i in range(1, top + 1):
                    a = arc[i]
                    if a >= 0:
                        flow[a] += 1
                    else:
                        flow[-a - 1] -= 1
                for i in range(top + 1):
                    onst[stk[i]] = False
                excess[s] -= 1; excess[t_] += 1; remaining -= 1; aug += 1
                # reverse arcs whose flow dropped to 0 vanish; cur pointers stay valid (they only skip)
    return flow, pi, phases, settled_total, aug


@njit(cache=True)
def decompose(n, fptr, head, origins, is_dest, flow):
    """Follow flow from each origin to a destination; returns dest node per origin (flow consumed)."""
    N = origins.shape[0]
    out = np.empty(N, np.int64)
    cur = fptr[:-1].copy()
    for i in range(N):
        x = origins[i]
        while True:
            if is_dest[x] and x != origins[i]:
                break
            while flow[cur[x]] == 0:
                cur[x] += 1
            e = cur[x]; flow[e] -= 1; x = head[e]
        is_dest[x] = False
        out[i] = x
    return out


def solve_graph_lap(G, o, d, alpha=0.0):
    """G: tuple from build_csr plus n. Returns (dest_of_origin, pi, stats)."""
    n, fptr, head, w, tail, rptr, rid = G
    exc = np.zeros(n, np.int64); exc[o] = 1; exc[d] = -1
    flow, pi, ph, st, aug = primal_dual(n, fptr, head, w, tail, rptr, rid, exc, alpha)
    is_dest = np.zeros(n, np.bool_); is_dest[d] = True
    cost = int((flow * w).sum())
    dest = decompose(n, fptr, head, o.astype(np.int64), is_dest, flow.copy())
    return dest, pi, {"phases": int(ph), "settled": int(st), "aug": int(aug), "flow_cost": cost}
