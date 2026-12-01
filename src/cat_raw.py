"""CatBoost with numerics (and their int/decimal parts) as native categorical features.
Usage: cat_raw.py name nfolds depth"""
import sys, time
import numpy as np, pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from common import *
from features import FLOAT_DEC

name, nf, depth = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tr, te = load(); y = tr[TARGET].values


def make(df):
    X = df[BASE].copy()
    cc = list(CATS)
    for c in NUMS:
        X[f"c_{c}"] = df[c].astype(str); cc.append(f"c_{c}")
        if c in FLOAT_DEC:
            s = FLOAT_DEC[c]; iv = np.round(df[c].values * s).astype(np.int64)
            X[f"ci_{c}"] = (iv // s).astype(str); X[f"cd_{c}"] = (iv % s).astype(str)
            cc += [f"ci_{c}", f"cd_{c}"]
    for c in CATS: X[c] = X[c].astype(str)
    return X, cc


X, cc = make(tr); XT, _ = make(te)
fl = folds(y); oof = np.zeros(len(y)); pred = 0; t = time.time(); sc = []
for k in range(nf):
    a, b = fl[k]
    m = CatBoostClassifier(iterations=20000, learning_rate=0.05, depth=depth, l2_leaf_reg=5,
                           eval_metric="AUC", task_type="GPU", border_count=254, od_type="Iter",
                           od_wait=600, verbose=0, random_seed=k, max_ctr_complexity=1)
    m.fit(Pool(X.iloc[a], y[a], cat_features=cc), eval_set=Pool(X.iloc[b], y[b], cat_features=cc))
    oof[b] = m.predict_proba(Pool(X.iloc[b], cat_features=cc))[:, 1]
    pred = pred + m.predict_proba(Pool(XT, cat_features=cc))[:, 1] / nf
    sc.append(roc_auc_score(y[b], oof[b]))
    print(k, m.best_iteration_, round(sc[-1], 5), f"{time.time()-t:.0f}s", flush=True)
print(name, "mean", round(np.mean(sc), 5), np.round(sc, 5))
if nf == 5:
    save(name, oof, pred, y)
