"""Fast GPU logistic stacker with L2 (+ optional L1) and optional non-negative weights. Nested over 5 folds.
Usage: stack_torch.py l2 l1 nonneg [--out name]"""
import sys, glob
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
from common import *

args = sys.argv[1:]
out = args[args.index("--out") + 1] if "--out" in args else None
l2, l1, nonneg = float(args[0]), float(args[1]), args[2] == "1"
EXCL = [e for e in os.environ.get("EXCL", "").split(",") if e]
OWN = "xgb4_x lr_x3 cat6_x lgb15_x nn_x xgb4_fe catraw6 cat6_fe lgb15_fe nn_te".split()
PUB = sorted(n for n in (os.path.basename(p)[:-8] for p in glob.glob(os.path.join(OOF, "pub_*_oof.npy"))) if not any(n.startswith("pub_" + e) for e in EXCL))
names = OWN + PUB
y = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=[TARGET])[TARGET].values.astype(int)
te = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])
q = lambda v: norm.ppf((rankdata(v) - 0.5) / len(v))
O = np.column_stack([q(np.load(f"{OOF}/{n}_oof.npy")) for n in names]).astype(np.float32)
T = np.column_stack([q(np.load(f"{OOF}/{n}_test.npy")) for n in names]).astype(np.float32)
dev = os.environ.get("DEV", "cuda")


def fit(X, yy):
    X = torch.tensor(X, device=dev); Y = torch.tensor(yy, dtype=torch.float32, device=dev)
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=500, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        ww = torch.nn.functional.softplus(w) if nonneg else w
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ ww + b, Y) + l2 * (ww ** 2).sum() + l1 * ww.abs().sum()
        loss.backward(); return loss
    opt.step(closure)
    ww = torch.nn.functional.softplus(w) if nonneg else w
    return ww.detach().cpu().numpy()


fl = folds(y); s = np.zeros(len(y)); pt = np.zeros(len(te))
for a, b in fl:
    w = fit(O[a], y[a]); s[b] = O[b] @ w; pt += rankdata(T @ w) / 5
print(f"l2={l2} l1={l1} nonneg={nonneg} n={len(names)} nested AUC {roc_auc_score(y, s):.5f}",
      [round(roc_auc_score(y[b], s[b]), 5) for a, b in fl], flush=True)
w = fit(O, y); top = np.argsort(-np.abs(w))[:12]
print("top weights:", [(names[i], round(float(w[i]), 3)) for i in top])
if out:
    np.save(f"{OOF}/stk_{out}_oof.npy", s); np.save(f"{OOF}/stk_{out}_test.npy", pt)
    write_sub(out, rankdata(pt) / len(pt), te)
