"""PILOT – build graphs from data already on disk (no downloads).

HCM: a small Ho Chi Minh City OpenStreetMap extract (Overpass JSON, 2026-11-26; see README), directed by oneway rules,
     two weightings: length (m) and free-flow time (s, speed by highway class – pilot assumption).
PA : SNAP roadNet-PA (unweighted, undirected), a BFS ball of ~N nodes around a seeded start node.
Files are untrusted data: only parsed as JSON / text, never executed. Run with python -I.
"""
import gzip, json, math
from collections import deque
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SRC = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "data", "osm_hcm_small")  # see README
SPEED_KMH = {"motorway": 60, "trunk": 50, "primary": 40, "secondary": 35, "tertiary": 30,
             "unclassified": 25, "residential": 20, "living_street": 10}


def _hav(a, b):
    la1, lo1 = map(math.radians, a); la2, lo2 = map(math.radians, b)
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


def _dir(tags):
    ow = tags.get("oneway", "").lower()
    if ow in ("yes", "true", "1"): return 1
    if ow in ("-1", "reverse"): return -1
    if ow in ("no", "false", "0"): return 0
    if tags.get("junction") in ("roundabout", "circular") or tags.get("highway") == "motorway": return 1
    return 0


def _largest_scc(n, src, dst, w):
    A = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    _, lab = connected_components(A, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    keep = lab == big
    new = -np.ones(n, dtype=np.int64); new[keep] = np.arange(keep.sum())
    m = keep[src] & keep[dst]
    return int(keep.sum()), new[src[m]], new[dst[m]], [x[m] for x in w], keep


def load_hcm():
    return load_osm(f"{SRC}/osm_hcm_duong.json", "HCM")


def load_osm(path, name):
    """Directed road graph (largest SCC) from an Overpass JSON file of highway ways. Untrusted file: JSON parse only."""
    osm = json.load(open(path, encoding="utf-8"))
    xy = {e["id"]: (e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node"}
    idx, coords = {}, []
    def nid(o):
        if o not in idx: idx[o] = len(coords); coords.append(xy[o])
        return idx[o]
    E = {}
    for w in (e for e in osm["elements"] if e["type"] == "way"):
        t = w.get("tags", {}); d = _dir(t)
        hw = t.get("highway", "residential").replace("_link", "")
        sp = SPEED_KMH.get(hw, 20) / 3.6
        nds = [n for n in w["nodes"] if n in xy]
        for a, b in zip(nds, nds[1:]):
            u, v = nid(a), nid(b)
            if u == v: continue
            L = _hav(coords[u], coords[v])
            for (p, q) in ([(u, v)] if d == 1 else [(v, u)] if d == -1 else [(u, v), (v, u)]):
                if (p, q) not in E or E[(p, q)][0] > L: E[(p, q)] = (L, L / sp)
    src = np.array([k[0] for k in E]); dst = np.array([k[1] for k in E])
    L = np.array([v[0] for v in E.values()]); T = np.array([v[1] for v in E.values()])
    n, s, d, (L, T), keep = _largest_scc(len(coords), src, dst, [L, T])
    C = np.array(coords)[keep]
    return {"name": name, "n": n, "src": s, "dst": d, "w_len": np.maximum(L, 0.01), "w_time": np.maximum(T, 0.01), "coords": C}


def load_pa(ball=40000, seed=7):
    with gzip.open(f"{SRC}/roadNet-PA.txt.gz", "rt") as f:
        pairs = [tuple(map(int, ln.split())) for ln in f if ln[0] != "#"]
    adj = {}
    for a, b in pairs:
        if a == b: continue
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    rng = np.random.default_rng(seed); keys = list(adj)
    start = keys[rng.integers(len(keys))]
    seen = {start: 0}; q = deque([start])
    while q and len(seen) < ball:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen[v] = len(seen); q.append(v)
                if len(seen) >= ball: break
    src, dst = [], []
    for u, iu in seen.items():
        for v in adj[u]:
            if v in seen: src.append(iu); dst.append(seen[v])
    src = np.array(src); dst = np.array(dst)
    n, s, d, (w,), _ = _largest_scc(len(seen), src, dst, [np.ones(len(src))])
    return {"name": "PA", "n": n, "src": s, "dst": d, "w_hop": w, "coords": None}
