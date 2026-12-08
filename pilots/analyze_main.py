"""Analysis for the main study, exactly as specified in docs/protocol_v1.md (section 2 and 5).
Run: python -I analyze_main.py   (from pilots/)"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "main")
B = 5000
rng = np.random.default_rng(12345)

df = pd.read_csv(os.path.join(OUT, "main_instances.csv"))
assert df["correct"].astype(str).str.lower().eq("true").all(), "incorrect solutions present"
meta = json.load(open(os.path.join(OUT, "main_meta.json")))
best = meta["best"]
df["gkey"] = np.where(df.group == "road", "road", df.dist)
df["unit"] = np.where(df.group == "road", df.dist, df.dist + "_" + df.inst.astype(str))

def unit_logs(sub, num, den, col="sec"):
    """Per-unit mean of log(num/den). Road: units are cities (mean over the city's instances)."""
    P = sub.pivot_table(index=["unit", "inst"], columns="method", values=col)
    P = P[[num, den]].dropna()
    lr = np.log(P[num] / P[den]).groupby(level=0).mean()
    return lr.values

def gm_ci(vals, level=95.0):
    m = float(np.exp(vals.mean()))
    bs = np.exp(np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(B)]))
    a = (100 - level) / 2
    return m, float(np.percentile(bs, a)), float(np.percentile(bs, 100 - a))

def share_ci(sub, a_num, a_den, b_num, b_den):
    """s = mean log(a_num/a_den) / mean log(b_num/b_den), bootstrap over units."""
    x = unit_logs(sub, a_num, a_den); y = unit_logs(sub, b_num, b_den)
    s = float(x.mean() / y.mean()) if y.mean() != 0 else np.nan
    bs = []
    for _ in range(B):
        idx = rng.integers(0, len(x), len(x))
        bs.append(x[idx].mean() / y[idx].mean() if y[idx].mean() != 0 else np.nan)
    return s, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

rows = []
methods = ["scipy", "lap", "nb_zero", "nb_jv", "crrt", "rowmin", "sinkK3", "rdn_free", "rdn_cpu", "oracle"]
for (g, N), sub in df.groupby(["gkey", "N"]):
    for m in methods:
        if m not in set(sub.method): continue
        for ref in ("scipy", "lap"):
            v = unit_logs(sub, m, ref); mm, lo, hi = gm_ci(v)
            rows.append({"gkey": g, "N": N, "method": m, "ref": ref, "gm_ratio": mm, "ci_lo": lo, "ci_hi": hi, "n_units": len(v)})
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "main_summary_ratios.csv"), index=False)

res = {"best_classical": best}
# H1
h1 = []
for N, sub in df[df.gkey == "dense"].groupby("N"):
    s, lo, hi = share_ci(sub, "scipy", "crrt", "scipy", "rdn_free")
    h1.append({"N": int(N), "s1": s, "ci_lo": lo, "ci_hi": hi, "pass": bool(s >= 0.5)})
res["H1"] = h1
# H2
h2 = []
for g in ("geom", "road"):
    for N, sub in df[df.gkey == g].groupby("N"):
        m, lo, hi = gm_ci(unit_logs(sub, "lap", "scipy"))
        s2, s2lo, s2hi = share_ci(sub, "lap", "crrt", "lap", "rdn_free")
        rec = {"gkey": g, "N": int(N), "lap_over_scipy": m, "ci_lo": lo, "ci_hi": hi, "slower_sig": bool(lo > 1),
               "s2": s2, "s2_lo": s2lo, "s2_hi": s2hi, "s2_pass": bool(s2 >= 0.5)}
        if N <= 4096:
            arr = sub[sub.method == "nb_jv"].arr_evals.astype(float).mean(); sc = sub[sub.method == "nb_zero"].scans.astype(float).mean()
            rec.update({"mean_arr_evals_nb_jv": arr, "mean_scans_nb_zero": sc, "arr_gt_scans": bool(arr > sc)})
        h2.append(rec)
res["H2"] = h2
# H3
h3 = []
for (g, N), sub in df.groupby(["gkey", "N"]):
    ref = best["road" if g == "road" else g]
    v = unit_logs(sub, "rdn_free", ref)
    m, lo, hi = gm_ci(v); _, blo, bhi = gm_ci(v, level=100 - 5 / 16)
    if hi < 1: cls = "network faster"
    elif lo > 1: cls = "network slower"
    elif lo >= 0.9 and hi <= 1.1: cls = "equivalent"
    else: cls = "inconclusive"
    mc, _, _ = gm_ci(unit_logs(sub, "rdn_cpu", ref))
    h3.append({"gkey": g, "N": int(N), "best": ref, "R": m, "ci_lo": lo, "ci_hi": hi, "bonf_lo": blo, "bonf_hi": bhi,
               "class": cls, "R_cpu": mc, "n_units": len(v)})
res["H3"] = h3
# H4
h4 = []
for N, sub in df[df.gkey == "road"].groupby("N"):
    m, lo, hi = gm_ci(unit_logs(sub, "rdn_free", "rowmin"))
    h4.append({"N": int(N), "rdn_over_rowmin": m, "ci_lo": lo, "ci_hi": hi, "H4_holds": bool(m >= 0.9)})
res["H4"] = h4
# H5
h5 = []
for (g, N), sub in df.groupby(["gkey", "N"]):
    ref = best["road" if g == "road" else g]
    h5.append({"gkey": g, "N": int(N), "oracle_over_scipy": gm_ci(unit_logs(sub, "oracle", "scipy"))[0],
               "oracle_over_best": gm_ci(unit_logs(sub, "oracle", ref))[0]})
res["H5"] = h5
# faithfulness (dense)
fa = []
for N, sub in df[df.gkey == "dense"].groupby("N"):
    g_r = sub[sub.method == "rdn_free"].greedy.astype(float).mean() / N
    g_c = sub[sub.method == "crrt"].greedy.astype(float).mean() / N
    P = sub.pivot_table(index="unit", columns="method", values="scans").astype(float)
    red = float(1 - np.exp(np.log(P["rdn_free"].clip(lower=1) / P["nb_zero"].clip(lower=1)).mean()))
    fa.append({"N": int(N), "greedy_rate_rdn": g_r, "greedy_rate_crrt": g_c, "scan_reduction_vs_nb_zero": red})
res["faithfulness_dense"] = fa
json.dump(res, open(os.path.join(OUT, "main_hypotheses.json"), "w"), indent=1)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
for k in ("H1", "H2", "H3", "H4", "H5", "faithfulness_dense"):
    print("==", k); print(pd.DataFrame(res[k]).round(3).to_string(index=False))
print("== ratios vs scipy (gm)")
print(S[S.ref == "scipy"].pivot_table(index=["gkey", "N"], columns="method", values="gm_ratio").round(3).to_string())
