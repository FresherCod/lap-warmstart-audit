"""Re-implementation of RowDualNet (Yavlovich et al., ICML 2026, arXiv 2605.09382, App. B-C) for the audit.

Faithful where the paper is explicit; where it is not, the choice is fixed here BEFORE any evaluation and marked [interp]:
- cost normalisation for features/targets: Cn = (C - min C) / std C                          [interp]
- 21 row features (Table 2); exact formulas for entropy temperature, near_best when min<=0,
  and norm_rank are not given                                                                   [interp]
- residual MLP, 3 blocks, H=192, GELU, LayerNorm; sparse refine with top-K=16 columns by reduced
  cost after a Min-Trick on the first estimate; edge MLP + attention-weighted sum               [interp: edge inputs]
- loss = MAE(centred u_hat, centred u*) + lambda * mean slack on ground-truth optimal edges, lambda = 1
"""
import numpy as np
import torch
import torch.nn as nn

K_LOCAL = 10
K_REFINE = 16
H = 192


def normalise(C):
    lo = float(C.min()); sd = float(C.std())
    sd = sd if sd > 0 else 1.0
    return ((C - lo) / sd).astype(np.float32), lo, sd


def row_features(C, Cn):
    """21 features per row (Table 2). C raw float64 (for near_best), Cn normalised float32."""
    n = C.shape[0]
    rmin = Cn.min(1); rmax = Cn.max(1); rmean = Cn.mean(1); rstd = Cn.std(1)
    a = -(Cn - rmin[:, None])                                    # softmax(-Cn) per row, temperature 1 [interp]
    lse = np.log(np.exp(a).sum(1))
    p = np.exp(a - lse[:, None])
    entropy = -(p * (a - lse[:, None])).sum(1)
    difficulty = np.log1p((n - 1) / (rmax - rmin + 1e-9))       # inverse mean sorted gap, log-scaled [interp]
    cmin_raw = C.min(1)
    thr = np.where(cmin_raw > 0, 1.1 * cmin_raw, cmin_raw + 1e-12)   # within 10% of row min [interp if min<=0]
    near_best = (C <= thr[:, None]).mean(1)
    is_col_best = np.bincount(Cn.argmin(0), minlength=n) / n
    part = np.partition(Cn, K_LOCAL - 1, axis=1)[:, :K_LOCAL]
    k_mean = part.mean(1); k_std = part.std(1)
    order = np.argsort(Cn, axis=0, kind="stable")              # rank of row i within each column
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(n)[:, None].repeat(n, 1), axis=0)
    rank = rank.astype(np.float32)
    rank_mean = rank.mean(1) / n; rank_std = rank.std(1) / n
    norm_rank = np.exp(-rank / K_LOCAL).mean(1)                # smoothed top-rank score [interp]
    idx = np.arange(n) / n
    pe = [f(2 * np.pi * fr * idx) for fr in (1, 2, 4, 8) for f in (np.sin, np.cos)]
    F = np.stack([rmin, rmax, rmean, rstd, entropy, difficulty, near_best, is_col_best,
                  k_mean, k_std, rank_mean, rank_std, norm_rank] + pe, axis=1)
    return F.astype(np.float32)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Linear(H, H))

    def forward(self, x):
        return x + self.f(x)


class RowDualNet(nn.Module):
    def __init__(self, d_in=21):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, H), nn.GELU(), nn.LayerNorm(H))
        self.blocks = nn.Sequential(Block(), Block(), Block())
        self.pre = nn.Linear(H, 1)
        self.edge = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, H))
        self.att = nn.Linear(H, 1)
        self.head = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Linear(H, 1))

    def forward(self, F, Cn):
        h = self.blocks(self.proj(F))
        u0 = self.pre(h).squeeze(1)
        v0 = (Cn - u0[:, None]).min(0).values                    # Min-Trick on first estimate
        R = Cn - u0[:, None] - v0[None, :]
        r, j = torch.topk(R, K_REFINE, dim=1, largest=False)    # sparse refine: K most competitive columns
        vj = v0[j] - v0.mean()
        e = self.edge(torch.stack([r, vj], dim=2))              # (n, K, H)
        w = torch.softmax(self.att(e).squeeze(2), dim=1)
        ctx = (w.unsqueeze(2) * e).sum(1)
        return u0 + self.head(h + ctx).squeeze(1)


def loss_fn(u_hat, u_star, Cn, col4row, lam=1.0):
    uc = u_hat - u_hat.mean(); sc = u_star - u_star.mean()
    mae = (uc - sc).abs().mean()
    v_hat = (Cn - u_hat[:, None]).min(0).values
    i = torch.arange(Cn.shape[0])
    slack = (Cn[i, col4row] - u_hat - v_hat[col4row]).clamp(min=0).mean()
    return mae + lam * slack, mae, slack


def predict(model, C, return_times=False):
    """Returns row potentials in the units of C (constant shift irrelevant under the Min-Trick)."""
    import time
    t0 = time.perf_counter()
    Cn, lo, sd = normalise(C)
    F = row_features(C, Cn)
    t1 = time.perf_counter()
    with torch.no_grad():
        u = model(torch.from_numpy(F), torch.from_numpy(Cn)).numpy().astype(np.float64)
    t2 = time.perf_counter()
    u = u * sd
    if return_times:
        return u, {"features_s": t1 - t0, "model_s": t2 - t1}
    return u
