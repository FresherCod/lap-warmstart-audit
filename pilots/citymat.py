"""Road-network LAP cost matrices: rows = N origin nodes, cols = N disjoint destination nodes, cost = shortest travel time (s)."""
import os, glob, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import graphs as G
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "osm")
def load_city(c):
    g = G.load_osm(os.path.join(DATA, c, f"{c}_roads.json"), c)
    return {"name": c, "n": g["n"], "A": csr_matrix((g["w_time"], (g["src"], g["dst"])), shape=(g["n"], g["n"]))}
def cities():
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(DATA, "*")))
def city_matrix(g, n, rng, chunk=256):
    nodes = rng.choice(g["n"], 2 * n, replace=False); o, d = nodes[:n], nodes[n:]
    C = np.empty((n, n))
    for k in range(0, n, chunk):
        C[k:k + chunk] = dijkstra(g["A"], directed=True, indices=o[k:k + chunk])[:, d]
    return np.ascontiguousarray(C)
