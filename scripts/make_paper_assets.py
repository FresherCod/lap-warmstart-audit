"""Generate LaTeX tables and pgfplots data for the manuscript from results/main (no hand-copied numbers).
Run: python -I scripts/make_paper_assets.py   (from the topic root)"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results", "main")
OUT_T = os.path.join(ROOT, "paper", "tables"); OUT_D = os.path.join(ROOT, "paper", "figdata")
os.makedirs(OUT_T, exist_ok=True); os.makedirs(OUT_D, exist_ok=True)
S = pd.read_csv(os.path.join(RES, "main_summary_ratios.csv"))
H = json.load(open(os.path.join(RES, "main_hypotheses.json")))
D = pd.read_csv(os.path.join(RES, "main_instances.csv"))
GN = {"dense": "Dense", "block": "Block", "geom": "Geometric", "road": "Road (7 cities)"}
ORDER = ["dense", "block", "geom", "road"]

def f(x, d=2):
    return f"{x:.{d}f}"

# Table 1: time ratio vs SciPy
meth = [("lap", "LAP"), ("crrt", "CR+RT"), ("rowmin", "Row-min"), ("rdn_free", "RDN (free)"), ("rdn_cpu", "RDN (CPU)"), ("oracle", "Oracle")]
lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule", "Data & $N$ & " + " & ".join(m[1] for m in meth) + r" \\", r"\midrule"]
for g in ORDER:
    for N in sorted(S.N.unique()):
        row = [GN[g] if N == 1024 else "", str(N)]
        for m, _ in meth:
            q = S[(S.gkey == g) & (S.N == N) & (S.method == m) & (S.ref == "scipy")]
            row.append(f(q.gm_ratio.iloc[0]) if len(q) else "--")
        lines.append(" & ".join(row) + r" \\")
    if g != ORDER[-1]: lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT_T, "tab_vs_scipy.tex"), "w").write("\n".join(lines) + "\n")

# Table 2: H3
lines = [r"\begin{tabular}{llllrl r}", r"\toprule",
         r"Data & $N$ & Best classical & $R$ [95\% CI] & Bonferroni CI & Verdict & $R_{\mathrm{CPU}}$ \\", r"\midrule"]
h3 = pd.DataFrame(H["H3"])
for g in ORDER:
    for _, r in h3[h3.gkey == g].sort_values("N").iterrows():
        lines.append(" & ".join([GN[g] if r.N == 1024 else "", str(r.N), {"rowmin": "Row-min", "crrt": "CR+RT"}[r.best],
                                 f"{f(r.R)} [{f(r.ci_lo)}, {f(r.ci_hi)}]", f"[{f(r.bonf_lo)}, {f(r.bonf_hi)}]",
                                 r["class"].replace("network ", "RDN "), f(r.R_cpu)]) + r" \\")
    if g != ORDER[-1]: lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT_T, "tab_h3.tex"), "w").write("\n".join(lines) + "\n")

# Table 3: H2
lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Data & $N$ & LAP/SciPy [95\% CI] & ARR row evaluations & SAP scans (no init.) & $s_2$ \\", r"\midrule"]
h2 = pd.DataFrame(H["H2"])
for g in ("geom", "road"):
    for _, r in h2[h2.gkey == g].sort_values("N").iterrows():
        arr = f"{r.mean_arr_evals_nb_jv:,.0f}" if pd.notna(r.get("mean_arr_evals_nb_jv", np.nan)) else "--"
        sc = f"{r.mean_scans_nb_zero:,.0f}" if pd.notna(r.get("mean_scans_nb_zero", np.nan)) else "--"
        lines.append(" & ".join([GN[g] if r.N == 1024 else "", str(r.N), f"{f(r.lap_over_scipy)} [{f(r.ci_lo)}, {f(r.ci_hi)}]",
                                 arr.replace(",", "{,}"), sc.replace(",", "{,}"), f(r.s2)]) + r" \\")
    if g == "geom": lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT_T, "tab_h2.tex"), "w").write("\n".join(lines) + "\n")

# Table 4: H1 + fidelity (dense)
h1 = pd.DataFrame(H["H1"]); fa = pd.DataFrame(H["faithfulness_dense"])
lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"$N$ & $s_1$ [95\% CI] & Greedy match (RDN) & Greedy match (CR+RT) & SAP-scan reduction vs.\ no init. \\", r"\midrule"]
for N in sorted(h1.N):
    a = h1[h1.N == N].iloc[0]; b = fa[fa.N == N].iloc[0]
    lines.append(f"{N} & {f(a.s1)} [{f(a.ci_lo)}, {f(a.ci_hi)}] & {100*b.greedy_rate_rdn:.0f}\\% & {100*b.greedy_rate_crrt:.0f}\\% & {100*b.scan_reduction_vs_nb_zero:.0f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT_T, "tab_h1_fidelity.tex"), "w").write("\n".join(lines) + "\n")

# Table 5: median absolute seconds at N = 8192
lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Data & SciPy & LAP & Row-min & RDN solve & RDN features+model & Oracle \\", r"\midrule"]
D["gkey"] = np.where(D.group == "road", "road", D.dist)
for g in ORDER:
    s = D[(D.gkey == g) & (D.N == 8192)]
    med = s.groupby("method").sec.median(); fs = s[s.method == "rdn_free"].seed_s.median()
    lines.append(" & ".join([GN[g]] + [f(med[m], 1) for m in ("scipy", "lap", "rowmin", "rdn_free")] + [f(fs, 1), f(med["oracle"], 1)]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT_T, "tab_abs_8192.tex"), "w").write("\n".join(lines) + "\n")

# Figure data: LAP/SciPy and CR+RT/SciPy vs N (geom, road); H3 R vs N (dense, geom, road)
for g in ("geom", "road", "dense"):
    rows = []
    for N in sorted(S.N.unique()):
        def get(m, ref="scipy"):
            q = S[(S.gkey == g) & (S.N == N) & (S.method == m) & (S.ref == ref)].iloc[0]; return q.gm_ratio, q.ci_lo, q.ci_hi
        lap_ = get("lap"); rm = get("rowmin"); rd = get("rdn_free")
        rows.append({"N": N, "lap": lap_[0], "lap_lo": lap_[0] - lap_[1], "lap_hi": lap_[2] - lap_[0],
                     "rowmin": rm[0], "rdn": rd[0]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_D, f"vs_scipy_{g}.dat"), sep=" ", index=False)
for g in ("dense", "geom", "road"):
    t = h3[h3.gkey == g].sort_values("N")
    pd.DataFrame({"N": t.N, "R": t.R, "lo": t.R - t.ci_lo, "hi": t.ci_hi - t.R}).to_csv(os.path.join(OUT_D, f"h3_{g}.dat"), sep=" ", index=False)

# numbers used in the text (single source)
num = {
    "n_instances": int((D.method == "oracle").sum()), "n_rows": int(len(D)),
    "h1": H["H1"], "h4": H["H4"], "h5": H["H5"],
    "lap_over_scipy_range_geom": [min(r["lap_over_scipy"] for r in H["H2"] if r["gkey"] == "geom"), max(r["lap_over_scipy"] for r in H["H2"] if r["gkey"] == "geom")],
    "lap_over_scipy_range_road": [min(r["lap_over_scipy"] for r in H["H2"] if r["gkey"] == "road"), max(r["lap_over_scipy"] for r in H["H2"] if r["gkey"] == "road")],
    "s2_range": [min(r["s2"] for r in H["H2"]), max(r["s2"] for r in H["H2"])],
    "rdn_free_vs_scipy_dense": {int(r.N): float(r.gm_ratio) for _, r in S[(S.gkey == "dense") & (S.method == "rdn_free") & (S.ref == "scipy")].iterrows()},
    "rdn_seed_s_median": {int(k): float(v) for k, v in D[D.method == "rdn_free"].groupby("N").seed_s.median().items()},
}
json.dump(num, open(os.path.join(ROOT, "paper", "numbers.json"), "w"), indent=1)
print("written", os.listdir(OUT_T), os.listdir(OUT_D))
print(json.dumps({k: num[k] for k in ("lap_over_scipy_range_geom", "lap_over_scipy_range_road", "s2_range", "rdn_free_vs_scipy_dense", "rdn_seed_s_median")}, indent=1))
