"""Blend OOF predictions: logit-rank transform + L2 logistic stacker, checked with fold CV.
Usage: blend.py name1 name2 ... [--out subname]"""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *

args = sys.argv[1:]
out = None
if "--out" in args:
    i = args.index("--out"); out = args[i + 1]; args = args[:i] + args[i + 2:]
names = args
y = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=[TARGET])[TARGET].values.astype(int)
te = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])


def tr(v):  # rank -> normal quantile (stable scale across models)
    return norm.ppf((rankdata(v) - 0.5) / len(v))


O = np.column_stack([tr(np.load(os.path.join(OOF, f"{n}_oof.npy"))) for n in names])
T = np.column_stack([tr(np.load(os.path.join(OOF, f"{n}_test.npy"))) for n in names])
for n, c in zip(names, O.T):
    print(f"{n:28s} {roc_auc_score(y, c):.5f}")
print("equal-weight      ", round(roc_auc_score(y, O.mean(1)), 5))
# nested: fit stacker on 4 folds, score on 5th
fl = folds(y); s = np.zeros(len(y))
for a, b in fl:
    m = LogisticRegression(C=1.0).fit(O[a], y[a]); s[b] = O[b] @ m.coef_[0]
print("stacker (nested)  ", round(roc_auc_score(y, s), 5))
m = LogisticRegression(C=1.0).fit(O, y)
w = m.coef_[0]; print("weights", dict(zip(names, np.round(w / w.sum(), 3))))
if out:
    p = T @ w
    write_sub(out, (rankdata(p) / len(p)), te)
