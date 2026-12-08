"""Train the RowDualNet re-implementation on synthetic dense + block instances (as the paper: synthetic only).
Run: python -I train_rdn.py   (from pilots/)
Labels: optimal row duals from the compiled solver (CR+RT, then SAP). Matrices are regenerated from seeds each epoch."""
import sys, os, json, time, platform
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import lapnb as B
import rdn
import pilotA1 as P

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "rdn_train"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a): print(*a, round(time.time() - T0, 1), flush=True)
torch.manual_seed(0); torch.set_num_threads(8)
EPOCHS = 40
TRAIN_N = (512, 1536, 2048, 3072); PER_CELL = 50

def make(d, N, seed):
    return np.ascontiguousarray(P.gen(d, N, np.random.default_rng(seed)))

def prep(items):
    out = []
    for d, N, seed in items:
        C = make(d, N, seed)
        c4r, u, v, _ = B.solve_jv(C, 0)
        Cn, lo, sd = rdn.normalise(C)
        out.append({"d": d, "N": N, "seed": seed, "F": rdn.row_features(C, Cn),
                    "u": (u / sd).astype(np.float32), "c4r": c4r.astype(np.int64)})
    return out

def batch_loss(model, it):
    C = make(it["d"], it["N"], it["seed"]); Cn, lo, sd = rdn.normalise(C)
    Ct = torch.from_numpy(Cn)
    uh = model(torch.from_numpy(it["F"]), Ct)
    return rdn.loss_fn(uh, torch.from_numpy(it["u"]), Ct, torch.from_numpy(it["c4r"]))

def main():
    B.solve_jv(np.random.default_rng(0).random((32, 32)), 0)
    tr_items = [(d, N, 100000 + 1000 * k + 10 * TRAIN_N.index(N) + (0 if d == "dense" else 1))
                for d in ("dense", "block") for N in TRAIN_N for k in range(PER_CELL)]
    va_items = [(d, 2048, 200000 + k + (0 if d == "dense" else 500)) for d in ("dense", "block") for k in range(10)]
    tr = prep(tr_items); log("train prepared", len(tr))
    va = prep(va_items); log("val prepared", len(va))
    model = rdn.RowDualNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    rng = np.random.default_rng(0); best = 1e18; hist = []
    for ep in range(EPOCHS):
        model.train(); tl = []
        for k in rng.permutation(len(tr)):
            loss, mae, slack = batch_loss(model, tr[k])
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(float(loss))
        model.eval()
        with torch.no_grad():
            vl = [tuple(float(x) for x in batch_loss(model, it)) for it in va]
        vloss = float(np.mean([x[0] for x in vl])); vmae = float(np.mean([x[1] for x in vl]))
        sched.step(vloss)
        hist.append({"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": vloss, "val_mae": vmae,
                     "lr": opt.param_groups[0]["lr"]})
        if vloss < best:
            best = vloss; torch.save(model.state_dict(), os.path.join(OUT, "rdn_best.pt"))
        log("epoch", ep, hist[-1])
        json.dump(hist, open(os.path.join(OUT, "history.json"), "w"), indent=1)
    # faithfulness check on validation (work, not time): greedy match rate and SAP scans vs SciPy-like zero init
    model.load_state_dict(torch.load(os.path.join(OUT, "rdn_best.pt")))
    model.eval(); chk = []
    for it in va:
        C = make(it["d"], it["N"], it["seed"])
        uh = rdn.predict(model, C)
        _, _, _, s_r = B.solve_seeded(C, uh, 0)
        _, _, _, s_z = B.solve_zero(C)
        _, _, _, s_c = B.solve_jv(C, 0)
        chk.append({"d": it["d"], "greedy_rate_rdn": s_r["greedy"] / it["N"], "greedy_rate_crrt": s_c["greedy"] / it["N"],
                    "scans_rdn": s_r["scans"], "scans_zero": s_z["scans"], "scans_crrt": s_c["scans"]})
    import pandas as pd
    df = pd.DataFrame(chk); df.to_csv(os.path.join(OUT, "val_work_check.csv"), index=False)
    print(df.groupby("d").mean().round(3).to_string())
    json.dump({"epochs": EPOCHS, "n_train": len(tr), "n_val": len(va), "best_val_loss": best,
               "seconds": round(time.time() - T0, 1), "python": platform.python_version(),
               "torch": torch.__version__, "numpy": np.__version__}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    log("finished")

if __name__ == "__main__":
    main()
