"""Compare feature sets on 2 folds with a fixed fast LGBM."""
import sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from common import *

tr, te = load()
y = tr[TARGET].values
fl = folds(y)[:2]
P = dict(objective="binary", metric="auc", learning_rate=0.06, num_leaves=7, min_child_samples=200,
         feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1,
         n_jobs=10, cat_smooth=50)

full = pd.concat([tr[BASE], te[BASE]], ignore_index=True)


def add_counts(df_tr, df_te, cols):
    for c in cols:
        vc = full[c].value_counts()
        df_tr[f"cnt_{c}"] = tr[c].map(vc).values
        df_te[f"cnt_{c}"] = te[c].map(vc).values


def te_fold(xa, ya, xb, col, smooth=50):
    """Target-encode col: fit on (xa, ya), transform xb. Also inner-KFold encode xa."""
    prior = ya.mean()
    def enc(fit_x, fit_y, apply_x):
        g = pd.DataFrame({"k": fit_x, "y": fit_y}).groupby("k")["y"].agg(["sum", "count"])
        v = (g["sum"] + prior * smooth) / (g["count"] + smooth)
        return pd.Series(apply_x).map(v).fillna(prior).values
    inner = np.zeros(len(xa))
    for i, j in StratifiedKFold(5, shuffle=True, random_state=1).split(xa, ya):
        inner[j] = enc(xa[i], ya[i], xa[j])
    return inner, enc(xa, ya, xb)


def run(name, Xtr, te_cols=()):
    s = []
    for a, b in fl:
        A, B = Xtr.iloc[a].copy(), Xtr.iloc[b].copy()
        for c in te_cols:
            key = tr[c].astype(str).values if isinstance(c, str) else tr[list(c)].astype(str).agg("_".join, axis=1).values
            nm = c if isinstance(c, str) else "_".join(c)
            A[f"te_{nm}"], B[f"te_{nm}"] = te_fold(key[a], y[a], key[b], c)
        m = lgb.train(P, lgb.Dataset(A, y[a], categorical_feature=CATS), 20000,
                      valid_sets=[lgb.Dataset(B, y[b], categorical_feature=CATS)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        s.append(roc_auc_score(y[b], m.predict(B, num_iteration=m.best_iteration)))
    print(f"{name:20s} {np.mean(s):.5f} {np.round(s,5)} it={m.best_iteration}", flush=True)


exp = sys.argv[1]
X = tr[BASE].copy(); Xt = te[BASE].copy()
if exp == "base":
    run("base", X)
elif exp == "counts":
    add_counts(X, Xt, NUMS); run("counts", X)
elif exp == "te_num":
    run("te_num", X, te_cols=NUMS)
elif exp == "ratios":
    X["amt_bal"] = tr.amount_usd / (tr.account_balance_usd + 1)
    X["amt_log"] = np.log1p(tr.amount_usd)
    X["dist_per_hr"] = tr.distance_from_home_km / (tr.hours_since_last_txn + 0.1)
    X["flags"] = tr[BOOLS].sum(1)
    X["vel_cnt"] = tr.velocity_score / (tr.txn_count_last_24h + 1)
    X["cents"] = (tr.amount_usd * 100).round().astype(int) % 100
    run("ratios", X)
elif exp == "pairs":
    import itertools
    pc = [p for p in itertools.combinations(CATS + ["cvv_retry_count", "auth_method"], 2) if p[0] != p[1]]
    pc = list(dict.fromkeys(pc))
    run("pairs", X, te_cols=pc)
