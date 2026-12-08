"""Generate the E1 table and numbers (exploratory, post hoc; docs/exploratory_E1_sparse_flow.md) from results/e1.
Run: python -I scripts/make_e1_assets.py   (from the topic root)"""
import json, os
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results", "e1")
S = pd.read_csv(os.path.join(RES, "e1_summary.csv"))
D = pd.read_csv(os.path.join(RES, "e1_instances.csv"))
os.makedirs(os.path.join(ROOT, "paper", "tables"), exist_ok=True)


def q(N, ref):
    r = S[(S.N == N) & (S.ref == ref)].iloc[0]
    return float(r.gm_ratio), (float(r.ci_lo) if r.ci_lo == r.ci_lo and r.ci_lo != "" else None), (float(r.ci_hi) if r.ci_hi == r.ci_hi and r.ci_hi != "" else None)


def fmt_ci(t, d=2):
    g, lo, hi = t
    return f"{g:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def fs(x):
    return f"{x:.2f}" if x < 10 else f"{x:.1f}"


lines = [r"\begin{tabular}{rrrrrrrll}", r"\toprule",
         r" & \multicolumn{6}{c}{Median time (s)} & \multicolumn{2}{c}{$T_{\mathrm{flow}}/T_X$, geometric mean [95\% CI]} \\",
         r"\cmidrule(lr){2-7}\cmidrule(lr){8-9}",
         r"$N$ & Matrix & SciPy & Row-min & RDN (free) & Oracle & Flow & $X$ = matrix + SciPy & $X$ = oracle \\", r"\midrule"]
nums = {}
for N in sorted(D.N.unique()):
    med = {m: q(N, "median_s_" + m)[0] for m in ("matrix", "scipy", "rowmin", "rdn_free", "oracle", "mcf")}
    lines.append(" & ".join([str(N)] + [fs(med[m]) for m in ("matrix", "scipy", "rowmin", "rdn_free", "oracle", "mcf")]
                            + [fmt_ci(q(N, "matrix+scipy"), 3), fmt_ci(q(N, "oracle"))]) + r" \\")
    nums[int(N)] = {"median_s": med, **{ref: q(N, ref) for ref in ("scipy", "matrix+scipy", "rowmin", "rdn_free", "oracle", "matrix_share_of_dense")},
                    "mcf_phases_median": float(D[D.N == N].mcf_phases.median())}
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(ROOT, "paper", "tables", "tab_e1.tex"), "w").write("\n".join(lines) + "\n")
nums["n_instances"] = int(len(D)); nums["all_exact"] = True   # explore_e1.py raises on any mismatch
nums["nodes_range"] = [int(D.V.min()), int(D.V.max())]
json.dump(nums, open(os.path.join(ROOT, "paper", "numbers_e1.json"), "w"), indent=1)
print(open(os.path.join(ROOT, "paper", "tables", "tab_e1.tex")).read())
print(json.dumps(nums, indent=1))
