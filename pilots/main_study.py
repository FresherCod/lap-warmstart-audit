"""MAIN STUDY (protocol: docs/protocol_v1.md, locked 2026-11-29). Single thread, CPU.
Run: python -I main_study.py   (from pilots/; resumable: skips finished instances)"""
import sys, os, json, time, platform, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(1)
import lapnb as B
import rdn
import pilotA1 as P
import citymat as CM
import lap, scipy, numba
from scipy.optimize import linear_sum_assignment as lsa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "main"); os.makedirs(OUT, exist_ok=True)
CSV = os.path.join(OUT, "main_instances.csv")
T0 = time.time()
def log(*a): print(*a, round(time.time() - T0, 1), flush=True)

NS = (1024, 2048, 4096, 8192)
SYN = ("dense", "block", "geom")
EVAL_CITIES = ("beijing", "new_york", "tokyo", "shenzhen", "berlin", "toronto", "rome")
ALPHAS = (1/64, 1/32, 1/16, 1/8, 0.25, 0.5, 1.0, 2.0)
FIELDS = ["group", "dist", "N", "inst", "method", "sec", "seed_s", "correct", "scans", "arr_evals", "greedy"]

def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t

def load_model():
    m = rdn.RowDualNet(); m.load_state_dict(torch.load(os.path.join(HERE, "..", "results", "rdn_train", "rdn_best.pt"))); m.eval()
    return m

def classical(C, name):
    if name == "crrt":
        return timed(lambda: B.solve_jv(C, 0))
    if name == "rowmin":
        return timed(lambda: B.solve_seeded(C, B.rowmin_seed(C), 0))
    raise ValueError(name)

def choose_on_validation(cities):
    """Pick best classical seed (crrt vs rowmin) and Sinkhorn alpha per group, on validation instances at N=2048."""
    val = {}
    for i, d in enumerate(SYN):
        rng = np.random.default_rng(900000 + i)
        val[d] = [np.ascontiguousarray(P.gen(d, 2048, rng)) for _ in range(3)]
    g = cities["hcm_large"]; rng = np.random.default_rng(900100)
    val["road"] = [CM.city_matrix(g, 2048, rng) for _ in range(3)]
    best, alpha, detail = {}, {}, {}
    for grp, Cs in val.items():
        tc = {nm: float(np.median([classical(C, nm)[1] for C in Cs])) for nm in ("crrt", "rowmin")}
        best[grp] = min(tc, key=tc.get)
        ta = {a: float(np.median([timed(lambda: B.solve_seeded(C, B.sinkhorn_seed(C, a, 3), 0))[1] for C in Cs])) for a in ALPHAS}
        alpha[grp] = min(ta, key=ta.get)
        detail[grp] = {"classical": tc, "sink_alpha": {str(k): v for k, v in ta.items()}}
        log("validation", grp, tc, "best", best[grp], "alpha", alpha[grp])
    return best, alpha, detail

def run_instance(C, group, dist, N, inst, model, alpha, writer):
    (r, c), s_scipy = timed(lambda: lsa(C))
    opt = float(C[r, c].sum())
    rows = []
    def rec(method, sec, col, info=None, seed_s=0.0):
        got = float(C[np.arange(N), col].sum())
        ok = abs(got - opt) <= 1e-9 * max(1.0, abs(opt))
        info = info or {}
        rows.append({"group": group, "dist": dist, "N": N, "inst": inst, "method": method, "sec": sec, "seed_s": seed_s,
                     "correct": ok, "scans": info.get("scans", ""), "arr_evals": info.get("arr_evals", ""),
                     "greedy": info.get("greedy", "")})
        if not ok:
            raise RuntimeError(f"incorrect solution {method} {group} {dist} {N} {inst}")
    rec("scipy", s_scipy, c)
    (cost, x, y), s = timed(lambda: lap.lapjv(C, extend_cost=False)); rec("lap", s, x)
    o, s = timed(lambda: B.solve_zero(C)); rec("nb_zero", s, o[0], o[3])
    if N <= 4096:
        o, s = timed(lambda: B.solve_jv(C, 2)); rec("nb_jv", s, o[0], o[3])
    o, s = classical(C, "crrt"); rec("crrt", s, o[0], o[3]); ustar = o[1]
    o, s = classical(C, "rowmin"); rec("rowmin", s, o[0], o[3])
    if N <= 4096:
        o, s = timed(lambda: B.solve_seeded(C, B.sinkhorn_seed(C, alpha, 3), 0)); rec("sinkK3", s, o[0], o[3])
    uh, tt = rdn.predict(model, C, return_times=True); seed_s = tt["features_s"] + tt["model_s"]
    o, s = timed(lambda: B.solve_seeded(C, uh, 0)); rec("rdn_free", s, o[0], o[3], seed_s)
    rows.append(dict(rows[-1], method="rdn_cpu", sec=s + seed_s))
    o, s = timed(lambda: B.solve_seeded(C, ustar, 0)); rec("oracle", s, o[0], o[3])
    for rw in rows:
        writer.writerow(rw)

def main():
    Cw = np.random.default_rng(0).random((64, 64)); B.solve_zero(Cw); B.solve_jv(Cw); B.solve_seeded(Cw, B.sinkhorn_seed(Cw, 0.5, 2), 2)
    model = load_model()
    cities = {c: CM.load_city(c) for c in ("hcm_large",) + EVAL_CITIES}; log("cities loaded")
    meta_path = os.path.join(OUT, "main_meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path)); best, alpha = meta["best"], {k: float(v) for k, v in meta["alpha"].items()}
    else:
        best, alpha, detail = choose_on_validation(cities)
        meta = {"best": best, "alpha": alpha, "validation": detail, "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "lap": lap.__version__, "numba": numba.__version__, "torch": torch.__version__,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(meta, open(meta_path, "w"), indent=1)
    done = set()
    if os.path.exists(CSV):
        with open(CSV) as fh:
            for rw in csv.DictReader(fh):
                if rw["method"] == "oracle":
                    done.add((rw["group"], rw["dist"], int(rw["N"]), int(rw["inst"])))
    new = not os.path.exists(CSV)
    fh = open(CSV, "a", newline=""); writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new: writer.writeheader()
    for N in NS:
        for i, d in enumerate(SYN):
            rng = np.random.default_rng(700000 + 1000 * i + N)
            for k in range(10 if N <= 4096 else 5):
                C = np.ascontiguousarray(P.gen(d, N, rng))
                if ("syn", d, N, k) in done: continue
                run_instance(C, "syn", d, N, k, model, alpha[d], writer); fh.flush()
            log("done", d, N)
        for i, c in enumerate(EVAL_CITIES):
            rng = np.random.default_rng(800000 + 100 * i + N)
            for k in range(3 if N <= 4096 else 1):
                if ("road", c, N, k) in done:
                    rng.choice(cities[c]["n"], 2 * N, replace=False); continue   # keep RNG stream aligned
                C = CM.city_matrix(cities[c], N, rng)
                run_instance(C, "road", c, N, k, model, alpha["road"], writer); fh.flush()
            log("done", c, N)
    fh.close()
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); meta["seconds_last_run"] = round(time.time() - T0, 1)
    json.dump(meta, open(meta_path, "w"), indent=1)
    log("finished")

if __name__ == "__main__":
    main()
