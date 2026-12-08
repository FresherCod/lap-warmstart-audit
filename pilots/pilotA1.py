"""PILOT A1 (pre-registered in docs/pilotA1_dangky_truoc.md). CPU only, no downloads.

Measures LAP solver WORK (SAP column scans + ARR row evaluations + seed O(N^2) passes) for:
sap_zero, jv_init, rowmin, sinkhorn_K, learned (RowDualNet-like re-implementation), oracle.
Run:  python -I pilotA1.py   (from pilots/)
"""
import sys, os, json, time, platform
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lapcore as L
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch, torch.nn as nn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "pilotA1")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a):
    print(*a, round(time.time() - T0, 1), flush=True)

N = 1000
K16 = 16
LEARNED_PASSES = 7  # partition(16)+argpartition, colmin/argmin, row mean/std (2), Min-Trick v0, R0 + partition (2)
JV_PASSES = 2       # column-min pass + reduction transfer
torch.manual_seed(0)
torch.set_num_threads(8)

# ---------------- instances ----------------
def gen(dist, n, rng, hcm=None):
    if dist == "dense":
        return rng.random((n, n))
    if dist == "block":
        Lg = max(1, n // 10)
        gr = rng.permutation(np.arange(n) % Lg); gc = rng.permutation(np.arange(n) % Lg)
        W = rng.geometric(1 / 250, size=(Lg, Lg)).astype(float)
        return np.maximum(W[gr][:, gc] + rng.normal(0, 10, (n, n)), 0.0)
    if dist == "geom":
        a = rng.random((n, 2)); b = rng.random((n, 2))
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    if dist == "hcm":
        nodes = rng.choice(hcm["n"], 2 * n, replace=False)
        D = dijkstra(hcm["A"], directed=True, indices=nodes[:n])
        return D[:, nodes[n:]]
    raise ValueError(dist)

def load_hcm_graph():
    import graphs
    g = graphs.load_hcm()
    A = csr_matrix((g["w_time"], (g["src"], g["dst"])), shape=(g["n"], g["n"]))
    return {"n": g["n"], "A": A}

def eps_scale(C):
    """Mean spread of each row's 16 cheapest costs (same scale s as the learned features)."""
    P = np.sort(np.partition(C, K16 - 1, axis=1)[:, :K16], axis=1)
    s = float((P[:, -1] - P[:, 0]).mean())
    return s if s > 0 else 1.0

# ---------------- learned seed ----------------
def stage1_feats(C):
    n = C.shape[0]
    idx = np.argpartition(C, K16 - 1, axis=1)[:, :K16]
    vals = np.take_along_axis(C, idx, 1)
    o = np.argsort(vals, axis=1)
    idx = np.take_along_axis(idx, o, 1); S = np.take_along_axis(vals, o, 1)
    colmin = C.min(0); cnt = np.bincount(C.argmin(0), minlength=n)
    s = float((S[:, -1] - S[:, 0]).mean()); s = s if s > 0 else 1.0
    gm, gs = C.mean(), C.std() + 1e-12
    f = np.concatenate([
        (S[:, 1:] - S[:, :1]) / s,
        ((S[:, 0] - S[:, 0].mean()) / s)[:, None],
        (S - colmin[idx]) / s,
        np.log1p(cnt)[:, None],
        ((C.mean(1) - gm) / gs)[:, None], (C.std(1) / gs)[:, None]], axis=1)
    return np.arcsinh(f).astype(np.float32), s, S[:, 0]

def stage2_feats(C, u0, t0, s):
    v0 = L.min_trick(C, u0)
    R = C - u0[:, None] - v0[None, :]
    P = np.sort(np.partition(R, K16 - 1, axis=1)[:, :K16], axis=1) / s
    return np.arcsinh(np.concatenate([P, t0[:, None]], 1)).astype(np.float32)

def mlp(d):
    return nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

def fit(model, Xtr, ytr, Xva, yva, epochs=40):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, hist = 1e18, None, []
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for k in range(0, len(Xt), 512):
            b = perm[k:k + 512]
            loss = (model(Xt[b]).squeeze(1) - yt[b]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            va = float((model(Xv).squeeze(1) - yv).abs().mean())
        hist.append(va)
        if va < best:
            best = va; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return hist

def target(C, ustar):
    _, s, rmin = stage1_feats(C)
    t = ustar - rmin; t = t - t.mean()
    return (t / s).astype(np.float32)

def predict(models, C):
    m1, m2 = models
    X1, s, rmin = stage1_feats(C)
    with torch.no_grad():
        t0 = m1(torch.from_numpy(X1)).squeeze(1).numpy().astype(float)
    u0 = rmin + s * t0
    X2 = stage2_feats(C, u0, t0, s)
    with torch.no_grad():
        r = m2(torch.from_numpy(X2)).squeeze(1).numpy().astype(float)
    return rmin + s * (t0 + r)

# ---------------- run one method ----------------
def run(C, method, opt_cost, ctx):
    w = L.Work(); t = time.perf_counter(); rho = np.nan
    if method == "sap_zero":
        out = L.solve_zero(C, w)
    elif method == "jv_init":
        w.seed_passes += JV_PASSES; out = L.solve_jv(C, w, 2)
    elif method == "jv_noarr":
        w.seed_passes += JV_PASSES; out = L.solve_jv(C, w, 0)
    else:
        base, arr = method.rsplit("_arr", 1); arr = int(arr)
        if base == "rowmin":
            uh = C.min(1); w.seed_passes += 1
        elif base.startswith("sinkhorn"):
            K = int(base.split("K")[1]); uh = L.sinkhorn_u(C, ctx["alpha"][K] * eps_scale(C), K, w)
            w.seed_passes += 1  # partition pass for eps scale
        elif base == "learned":
            uh = predict(ctx["models"], C); w.seed_passes += LEARNED_PASSES
        elif base == "oracle":
            uh = ctx["ustar"]
        out, rho = L.solve_seeded(C, uh, w, arr)
    sec = time.perf_counter() - t
    got = L.cost_of(C, out[2])
    ok = abs(got - opt_cost) <= 1e-9 * max(1.0, abs(opt_cost))
    return {"method": method, "scans": w.scans, "arr_evals": w.arr_evals, "W": w.total_sap(),
            "seed_passes": w.seed_passes, "W_total": w.total_all(C.shape[0]), "greedy_assigned": w.greedy_assigned,
            "rho": rho, "sec_numpy": sec, "correct": bool(ok)}

def main():
    hcm = load_hcm_graph(); log("hcm graph", hcm["n"])
    # ---- training data (dense + block), labels from jv solver ----
    rng = np.random.default_rng(101)
    def labelled(dist, n, rng):
        C = gen(dist, n, rng, hcm); u = L.solve_jv(C, L.Work())[0]; return C, u
    tr = [labelled(d, n, rng) for d in ("dense", "block") for n in [500, 1000] * 20]
    rng = np.random.default_rng(202)
    val = {d: [labelled(d, N, rng) for _ in range(5)] for d in ("dense", "block", "geom", "hcm")}
    log("labels done", len(tr))
    X1 = np.concatenate([stage1_feats(C)[0] for C, _ in tr]); y = np.concatenate([target(C, u) for C, u in tr])
    vtr = val["dense"] + val["block"]
    X1v = np.concatenate([stage1_feats(C)[0] for C, _ in vtr]); yv = np.concatenate([target(C, u) for C, u in vtr])
    m1 = mlp(X1.shape[1]); h1 = fit(m1, X1, y, X1v, yv)
    def s2(data):
        Xs, ys = [], []
        for C, u in data:
            X, s, rmin = stage1_feats(C)
            with torch.no_grad():
                t0 = m1(torch.from_numpy(X)).squeeze(1).numpy().astype(float)
            r = target(C, u) - t0; r = r - r.mean()
            Xs.append(stage2_feats(C, rmin + s * t0, t0, s)); ys.append(r.astype(np.float32))
        return np.concatenate(Xs), np.concatenate(ys)
    X2, y2 = s2(tr); X2v, y2v = s2(vtr)
    m2 = mlp(X2.shape[1]); h2 = fit(m2, X2, y2, X2v, y2v)
    models = (m1, m2)
    log("trained", min(h1), min(h2))
    # ---- choose Sinkhorn alpha per distribution and K on validation (arr=0) ----
    alpha = {}
    for d in val:
        alpha[d] = {}
        for K in (3, 10, 30):
            sc = {}
            for a in (1/64, 1/32, 1/16, 1/8, 0.25, 0.5, 1.0, 2.0):
                ws = []
                for C, u in val[d]:
                    w = L.Work(); f = L.sinkhorn_u(C, a * eps_scale(C), K, w)
                    L.solve_seeded(C, f, w, 0); ws.append(w.total_sap())
                sc[a] = float(np.exp(np.mean(np.log(np.maximum(ws, 1)))))
            alpha[d][K] = min(sc, key=sc.get)
            log("alpha", d, K, sc, "->", alpha[d][K])
    # learned-seed validation check (informative)
    lv = {}
    for d in val:
        r = []
        for C, u in val[d]:
            wl = L.Work(); L.solve_seeded(C, predict(models, C), wl, 0)
            wj = L.Work(); L.solve_jv(C, wj, 2); r.append(max(wl.total_sap(), 1) / max(wj.total_sap(), 1))
        lv[d] = float(np.exp(np.mean(np.log(r))))
    log("learned/jv on validation", lv)
    # ---- evaluation ----
    methods = ["sap_zero", "jv_init", "jv_noarr"] + [f"{b}_arr{a}" for b in
               ["rowmin", "sinkhornK3", "sinkhornK10", "sinkhornK30", "learned", "oracle"] for a in (0, 2)]
    rows = []
    for d, seed in (("dense", 303), ("block", 303), ("geom", 303), ("hcm", 404)):
        rng = np.random.default_rng(seed)
        for k in range(10):
            C = gen(d, N, rng, hcm)
            r_, c_ = linear_sum_assignment(C); opt = float(C[r_, c_].sum())
            ustar = L.solve_jv(C, L.Work())[0]
            ctx = {"alpha": alpha[d], "models": models, "ustar": ustar}
            for m in methods:
                rec = run(C, m, opt, ctx); rec.update(dist=d, inst=k); rows.append(rec)
        log("eval", d)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "pilotA1_instances.csv"), index=False)
    assert df["correct"].all(), "incorrect solution found"
    # ---- summary ----
    B = np.random.default_rng(7)
    summ = []
    for d in df.dist.unique():
        sub = df[df.dist == d]
        P = sub.pivot(index="inst", columns="method", values="W").clip(lower=1)
        PT = sub.pivot(index="inst", columns="method", values="W_total").clip(lower=1)
        for m in methods:
            lr = np.log(P[m] / P["jv_init"]).values
            boots = [np.exp(lr[B.integers(0, len(lr), len(lr))].mean()) for _ in range(2000)]
            summ.append({"dist": d, "method": m,
                         "gm_W": float(np.exp(np.log(P[m]).mean())),
                         "ratio_vs_jv": float(np.exp(lr.mean())),
                         "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5)),
                         "G_vs_jv": float(1 - np.exp(lr.mean())),
                         "ratio_vs_sapzero": float(np.exp(np.log(P[m] / P["sap_zero"]).mean())),
                         "ratio_total_vs_jv": float(np.exp(np.log(PT[m] / PT["jv_init"]).mean())),
                         "mean_seed_passes": float(sub[sub.method == m].seed_passes.mean()),
                         "mean_greedy_assigned": float(sub[sub.method == m].greedy_assigned.mean()),
                         "mean_sec_numpy": float(sub[sub.method == m].sec_numpy.mean())})
    S = pd.DataFrame(summ); S.to_csv(os.path.join(OUT, "pilotA1_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(S.round(3).to_string())
    json.dump({"alpha": {d: {str(k): v for k, v in a.items()} for d, a in alpha.items()},
               "val_mae_stage1": h1, "val_mae_stage2": h2, "learned_over_jv_validation": lv,
               "n_train_instances": len(tr), "seconds": round(time.time() - T0, 1),
               "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
              open(os.path.join(OUT, "pilotA1_meta.json"), "w"), indent=1)
    log("done")

if __name__ == "__main__":
    main()
