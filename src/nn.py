"""MLP with periodic numeric embeddings on the LR design matrix. Usage: nn.py name nfolds seed"""
import sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from common import *
from features import get
from lr_test import design

name = sys.argv[1]; nf = int(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
y = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=[TARGET])[TARGET].values.astype(int)
fl = folds(y); dev = "cuda"


class PLR(nn.Module):  # periodic embedding per feature
    def __init__(self, n, k=16, d=16, sigma=0.1):
        super().__init__()
        self.c = nn.Parameter(torch.randn(n, k) * sigma)
        self.l = nn.Parameter(torch.randn(n, 2 * k, d) / np.sqrt(2 * k)); self.b = nn.Parameter(torch.zeros(n, d))
    def forward(self, x):
        v = 2 * np.pi * x[..., None] * self.c
        v = torch.cat([torch.sin(v), torch.cos(v)], -1)
        return torch.relu(torch.einsum("bnk,nkd->bnd", v, self.l) + self.b).flatten(1)


class Net(nn.Module):
    def __init__(self, n_emb, n_rest, h=128, p=0.4):
        super().__init__()
        self.emb = PLR(n_emb)
        self.mlp = nn.Sequential(nn.Linear(n_emb * 16 + n_rest, h), nn.SiLU(), nn.Dropout(p),
                                 nn.Linear(h, h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, 1))
        self.lin = nn.Linear(n_emb + n_rest, 1)  # wide linear part
        self.ne = n_emb
    def forward(self, x):
        e = x[:, :self.ne]
        return (self.mlp(torch.cat([self.emb(e), x[:, self.ne:]], 1)) + self.lin(x)).squeeze(1)


def pr(m, X):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 16384):
            out.append(torch.sigmoid(m(X[i:i + 16384])).float().cpu().numpy())
    return np.concatenate(out)


t = time.time(); oof = np.zeros(len(y)); pred = 0; sc = []
for k in range(nf):
    a, b = fl[k]; A, B, T, cols = get(k); st = {"y": y[a]}
    ZA, ZB, ZT = [design(X, cols, i == 0, st, "cnt") for i, X in enumerate([A, B, T])]
    ZA, ZB, ZT = [np.clip(Z, -5, 5) for Z in (ZA, ZB, ZT)]
    ncont = ZA.shape[1] - st["oh"].transform(A[:1, np.isin(cols, CATS + ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes"])]).shape[1]
    XA, XB, XT = [torch.tensor(Z, device=dev) for Z in (ZA, ZB, ZT)]
    YA = torch.tensor(y[a], dtype=torch.float32, device=dev)
    torch.manual_seed(seed * 10 + k)
    m = Net(ncont, ZA.shape[1] - ncont).to(dev)
    ep = int(os.environ.get("EP", 4)); bs = 4096; steps = ep * (len(a) // bs)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=float(os.environ.get("WD", 1e-3)))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss(); best, bp, bt = 0, None, None
    for e in range(ep):
        m.train(); perm = torch.randperm(len(a), device=dev)
        for i in range(len(a) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            opt.zero_grad(); lossf(m(XA[idx]), YA[idx]).backward(); opt.step(); sch.step()
        pb = pr(m, XB); s = roc_auc_score(y[b], pb)
        print(f"  fold {k} ep {e} {s:.5f}", flush=True)
    best, bp, bt = s, pb, pr(m, XT)  # last epoch (no val-based selection)
    # note: epoch picked on val fold (mild optimism); with one-cycle the last epochs are usually best
    oof[b] = bp; pred = pred + bt / nf; sc.append(best)
    print(k, round(best, 5), f"{time.time()-t:.0f}s", flush=True)
print(name, "mean", round(np.mean(sc), 5), np.round(sc, 5))
if nf == 5:
    save(name, oof, pred, y)
