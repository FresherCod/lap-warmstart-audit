"""EXPLORATORY E1 (post hoc; plan: docs/exploratory_E1_sparse_flow.md, written 2026-12-01 before running).
Exact sparse min-cost flow on the main-study road instances vs the dense pipeline. Single thread, CPU.
Run (from pilots/):  python -I explore_e1.py        then analysis is appended automatically."""
import sys, os, json, time, platform, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(1)
import lapnb as B
import rdn, mcf
import citymat as CM
import scipy, numba
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linear_sum_assignment as lsa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e1"); os.makedirs(OUT, exist_ok=True)
CSV = os.path.join(OUT, "e1_instances.csv")
NS = (1024, 2048, 4096, 8192)
EVAL_CITIES = ("beijing", "new_york", "tokyo", "shenzhen", "berlin", "toronto", "rome")
ALPHA = 0.5
METHODS = ("matrix", "scipy", "rowmin", "rdn_free", "oracle", "mcf")
T0 = time.time()
def log(*a): print(*a, round(time.time() - T0, 1), flush=True)
def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t


def run():
    Cw = np.random.default_rng(0).random((64, 64)); B.solve_zero(Cw); B.solve_jv(Cw); B.solve_seeded(Cw, Cw.min(1), 0)
    model = rdn.RowDualNet(); model.load_state_dict(torch.load(os.path.join(HERE, "..", "results", "rdn_train", "rdn_best.pt"))); model.eval()
    rows = []
    for N in NS:
        for i, c in enumerate(EVAL_CITIES):
            g = CM.load_city(c); A = g["A"].tocsr(); A.data = np.round(A.data * 1000.0)   # integer milliseconds
            co = A.tocoo(); Gs = (g["n"],) + mcf.build_csr(g["n"], co.row.astype(np.int64), co.col.astype(np.int64), co.data.astype(np.int64))
            mcf.solve_graph_lap(Gs, np.array([0, 1]), np.array([2, 3]), ALPHA)   # JIT warm-up (cached)
            rng = np.random.default_rng(800000 + 100 * i + N)
            for k in range(3 if N <= 4096 else 1):
                nodes = rng.choice(g["n"], 2 * N, replace=False); o, d = nodes[:N], nodes[N:]
                rec = {"city": c, "N": N, "inst": k, "V": g["n"], "E": A.nnz}
                t = time.perf_counter()
                C = np.empty((N, N))
                for s in range(0, N, 256):
                    C[s:s + 256] = dijkstra(A, directed=True, indices=o[s:s + 256])[:, d]
                C = np.ascontiguousarray(C); rec["matrix"] = time.perf_counter() - t
                (r, cc), rec["scipy"] = timed(lambda: lsa(C)); opt = float(C[r, cc].sum()); rec["opt_ms"] = opt
                def chk(col, name):
                    if float(C[np.arange(N), col].sum()) != opt:
                        raise RuntimeError(f"incorrect {name} {c} {N} {k}")
                out, rec["rowmin"] = timed(lambda: B.solve_seeded(C, B.rowmin_seed(C), 0)); chk(out[0], "rowmin"); rec["scans_rowmin"] = out[3]["scans"]
                uh = rdn.predict(model, C)
                out, rec["rdn_free"] = timed(lambda: B.solve_seeded(C, uh, 0)); chk(out[0], "rdn_free"); rec["scans_rdn"] = out[3]["scans"]
                ustar = B.solve_jv(C, 0)[1]
                out, rec["oracle"] = timed(lambda: B.solve_seeded(C, ustar, 0)); chk(out[0], "oracle"); rec["scans_oracle"] = out[3]["scans"]
                (dest, pi, st), rec["mcf"] = timed(lambda: mcf.solve_graph_lap(Gs, o, d, ALPHA))
                col = {int(x): j for j, x in enumerate(d)}; perm = np.array([col[int(x)] for x in dest])
                if st["flow_cost"] != opt or sorted(perm.tolist()) != list(range(N)):
                    raise RuntimeError(f"mcf mismatch {c} {N} {k} {st['flow_cost']} {opt}")
                chk(perm, "mcf"); rec.update({"mcf_" + key: v for key, v in st.items()})
                rows.append(rec); log(c, N, k, {m: round(rec[m], 3) for m in METHODS})
                del C
            with open(CSV, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
               "torch": torch.__version__, "alpha": ALPHA, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "seconds": round(time.time() - T0, 1)}, open(os.path.join(OUT, "e1_meta.json"), "w"), indent=1)
    return rows


def analyze(rows):
    rng = np.random.default_rng(12345); out = []
    for N in NS:
        R = [r for r in rows if r["N"] == N]
        for ref in ("scipy", "matrix+scipy", "rowmin", "rdn_free", "oracle"):
            per_city = []
            for c in EVAL_CITIES:
                v = [np.log(r["mcf"] / (r["matrix"] + r["scipy"] if ref == "matrix+scipy" else r[ref])) for r in R if r["city"] == c]
                per_city.append(np.mean(v))
            per_city = np.array(per_city)
            bs = rng.choice(per_city, (5000, len(per_city)), replace=True).mean(1)
            out.append({"N": N, "ref": ref, "gm_ratio": float(np.exp(per_city.mean())), "ci_lo": float(np.exp(np.quantile(bs, 0.025))),
                        "ci_hi": float(np.exp(np.quantile(bs, 0.975))), "n_cities": len(per_city)})
        share = [r["matrix"] / (r["matrix"] + r["scipy"]) for r in R]
        med = {m: float(np.median([r[m] for r in R])) for m in METHODS}
        out.append({"N": N, "ref": "matrix_share_of_dense", "gm_ratio": float(np.median(share)), "ci_lo": float(min(share)), "ci_hi": float(max(share)), "n_cities": 7})
        log(N, "median s", {m: round(v, 3) for m, v in med.items()}, "mcf phases median", float(np.median([r["mcf_phases"] for r in R])))
        for m, v in med.items():
            out.append({"N": N, "ref": "median_s_" + m, "gm_ratio": v, "ci_lo": "", "ci_hi": "", "n_cities": 7})
    with open(os.path.join(OUT, "e1_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for o_ in out:
        if not o_["ref"].startswith("median"):
            log(o_)


if __name__ == "__main__":
    analyze(run())
