"""Stacker variants on all OOF members (nested over the same 5 folds)."""
import sys, glob
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *

OWN = "xgb4_x lr_x3 cat6_x lgb15_x nn_x xgb4_fe catraw6 cat6_fe lgb15_fe nn_te".split()
PUB = sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(OOF, "pub_*_oof.npy")))
names = OWN + PUB
tr, te = load(); y = tr[TARGET].values
q = lambda v: norm.ppf((rankdata(v) - 0.5) / len(v))
O = np.column_stack([q(np.load(f"{OOF}/{n}_oof.npy")) for n in names])
T = np.column_stack([q(np.load(f"{OOF}/{n}_test.npy")) for n in names])
fl = folds(y)
mode = sys.argv[1]
s = np.zeros(len(y)); pt = np.zeros(len(te))
for a, b in fl:
    if mode.startswith("lr"):
        C = float(mode[2:])
        m = LogisticRegression(C=C, max_iter=2000).fit(O[a], y[a])
        s[b] = O[b] @ m.coef_[0]; pt += T @ m.coef_[0] / 5
    elif mode == "lgb":
        raw = ["cvv_retry_count", "auth_method", "merchant_risk_score", "velocity_score", "merchant_category", "channel"]
        XA = np.hstack([O[a], tr[raw].values[a]]); XB = np.hstack([O[b], tr[raw].values[b]]); XT = np.hstack([T, te[raw].values])
        p = dict(objective="binary", metric="auc", learning_rate=0.01, num_leaves=4, min_child_samples=500,
                 feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=10)
        # inner early-stopping split from the training part only
        idx = np.random.RandomState(0).permutation(len(a)); cut = int(len(a) * 0.85)
        m = lgb.train(p, lgb.Dataset(XA[idx[:cut]], y[a][idx[:cut]]), 5000,
                      valid_sets=[lgb.Dataset(XA[idx[cut:]], y[a][idx[cut:]])],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        s[b] = m.predict(XB, num_iteration=m.best_iteration); pt += rankdata(m.predict(XT, num_iteration=m.best_iteration)) / 5
print(mode, "nested AUC", round(roc_auc_score(y, s), 5), [round(roc_auc_score(y[b], s[b]), 5) for a, b in fl])
if len(sys.argv) > 2:
    np.save(f"{OOF}/stack_{mode}_oof.npy", s); np.save(f"{OOF}/stack_{mode}_test.npy", pt)
    write_sub(sys.argv[2], rankdata(pt) / len(pt), te)
