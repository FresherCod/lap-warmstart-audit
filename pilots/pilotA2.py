"""PILOT A2 (pre-registered: docs/pilotA2_dangky_truoc.md). Wall-clock, single thread, CPU.
Run: python -I pilotA2.py  (from pilots/)"""
import sys, os, json, time, platform
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lapnb as B
import pilotA1 as P
import lap, scipy, numba
from scipy.optimize import linear_sum_assignment as lsa
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "pilotA2"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a): print(*a, round(time.time() - T0, 1), flush=True)
ALPHAS = (1/64, 1/32, 1/16, 1/8, 0.25, 0.5, 1.0, 2.0)

def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t

def run(m, C, ctx):
    if m == "scipy":
        (r, c), s = timed(lambda: lsa(C)); return c, s, {}
    if m == "lap":
        (cost, x, y), s = timed(lambda: lap.lapjv(C, extend_cost=False)); return x, s, {}
    if m == "nb_zero":
        o, s = timed(lambda: B.solve_zero(C)); return o[0], s, o[3]
    if m == "nb_jv":
        o, s = timed(lambda: B.solve_jv(C, 2)); return o[0], s, o[3]
    if m == "nb_jv_noarr":
        o, s = timed(lambda: B.solve_jv(C, 0)); return o[0], s, o[3]
    if m == "nb_rowmin":
        o, s = timed(lambda: B.solve_seeded(C, B.rowmin_seed(C), 0)); return o[0], s, o[3]
    if m.startswith("nb_sinkK"):
        K = int(m[len("nb_sinkK"):]); a = ctx["alpha"][K]
        o, s = timed(lambda: B.solve_seeded(C, B.sinkhorn_seed(C, a, K), 0)); return o[0], s, o[3]
    if m == "nb_oracle":
        o, s = timed(lambda: B.solve_seeded(C, ctx["ustar"], 0)); return o[0], s, o[3]
    raise ValueError(m)

def main():
    hcm = P.load_hcm_graph()
    Cw = np.random.default_rng(0).random((64, 64))  # JIT warm-up
    B.solve_zero(Cw); B.solve_jv(Cw); B.solve_seeded(Cw, B.sinkhorn_seed(Cw, 0.5, 2), 2)
    methods = ["scipy", "lap", "nb_zero", "nb_jv", "nb_jv_noarr", "nb_rowmin", "nb_sinkK3", "nb_sinkK10", "nb_oracle"]
    rows, alphas = [], {}
    for N in (1024, 2048, 4096):
        for d in ("dense", "block", "geom", "hcm"):
            rng = np.random.default_rng(5000 + N)
            val = [np.ascontiguousarray(P.gen(d, N, rng, hcm)) for _ in range(3)]
            al = {}
            for K in (3, 10):
                sc = {}
                for a in ALPHAS:
                    sc[a] = float(np.median([timed(lambda: B.solve_seeded(C, B.sinkhorn_seed(C, a, K), 0))[1] for C in val]))
                al[K] = min(sc, key=sc.get)
            alphas[f"{d}_{N}"] = al
            rng = np.random.default_rng(6000 + N)
            for k in range(5):
                C = np.ascontiguousarray(P.gen(d, N, rng, hcm))
                r_, c_ = lsa(C); opt = float(C[r_, c_].sum())
                ustar = B.solve_jv(C)[1]
                for m in methods:
                    col, sec, info = run(m, C, {"alpha": al, "ustar": ustar})
                    got = float(C[np.arange(N), col].sum())
                    rows.append({"N": N, "dist": d, "inst": k, "method": m, "sec": sec,
                                 "correct": abs(got - opt) <= 1e-9 * max(1, abs(opt)),
                                 "scans": info.get("scans", np.nan), "arr_evals": info.get("arr_evals", np.nan),
                                 "greedy": info.get("greedy", np.nan)})
            log("done", N, d, al)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "pilotA2_instances.csv"), index=False)
    df = pd.DataFrame(rows); assert df.correct.all()
    S = []
    for (N, d), sub in df.groupby(["N", "dist"]):
        Pv = sub.pivot(index="inst", columns="method", values="sec")
        for m in methods:
            S.append({"N": N, "dist": d, "method": m, "median_sec": float(Pv[m].median()),
                      "gm_vs_scipy": float(np.exp(np.log(Pv[m] / Pv["scipy"]).mean())),
                      "gm_vs_lap": float(np.exp(np.log(Pv[m] / Pv["lap"]).mean()))})
    S = pd.DataFrame(S); S.to_csv(os.path.join(OUT, "pilotA2_summary.csv"), index=False)
    pd.set_option("display.width", 200); print(S.round(3).to_string())
    json.dump({"alpha": {k: {str(a): b for a, b in v.items()} for k, v in alphas.items()}, "seconds": round(time.time() - T0, 1),
               "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
               "lap": lap.__version__, "numba": numba.__version__}, open(os.path.join(OUT, "pilotA2_meta.json"), "w"), indent=1)
    log("finished")

if __name__ == "__main__":
    main()
