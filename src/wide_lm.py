"""Wide linear model: sparse one-hot of every exact value / int part / decimal part / digit / pair,
plus spline-expanded numerics. L2 logistic regression (a regularized TE without inner-fold noise).
Usage: wide_lm.py name nfolds C [groups]"""
import sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.metrics import roc_auc_score
from common import *
from features import keys

name, nf, C = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
groups = sys.argv[4].split(",") if len(sys.argv) > 4 else ["x", "i", "d", "g", "p"]
tr, te = load(); y = tr[TARGET].values
Ktr, Kte = keys(tr), keys(te)
names = [n for n in Ktr if n.split("_")[0] in groups]
K = pd.DataFrame({n: np.concatenate([Ktr[n], Kte[n]]) for n in names})
for c in CATS + BOOLS: K[f"c_{c}"] = np.concatenate([tr[c].values, te[c].values])
# min_frequency folds rare values into an "infrequent" bucket
oh = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, dtype=np.float32)
H = oh.fit_transform(K.astype(np.int64)).tocsr()
N = np.vstack([tr[NUMS].values, te[NUMS].values]).astype(np.float64)
N = np.sign(N) * np.log1p(np.abs(N))
N = StandardScaler().fit_transform(N)
S = SplineTransformer(n_knots=8, degree=3).fit_transform(N)
X = sp.hstack([H, sp.csr_matrix(np.hstack([N, S]).astype(np.float32))]).tocsr()
Xtr, Xte = X[:len(tr)], X[len(tr):]
print("design", X.shape, X.nnz, flush=True)
fl = folds(y); oof = np.zeros(len(y)); pred = 0; t = time.time(); sc = []
for k in range(nf):
    a, b = fl[k]
    m = LogisticRegression(C=C, max_iter=3000, tol=1e-5).fit(Xtr[a], y[a])
    oof[b] = m.predict_proba(Xtr[b])[:, 1]; pred = pred + m.predict_proba(Xte)[:, 1] / nf
    sc.append(roc_auc_score(y[b], oof[b]))
    print(k, round(sc[-1], 5), f"{time.time()-t:.0f}s", flush=True)
print(name, C, groups, "mean", round(np.mean(sc), 5), np.round(sc, 5))
if nf == 5:
    save(name, oof, pred, y)
