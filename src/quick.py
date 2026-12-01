"""Fast experiments on a 3-fold subset to explore model families."""
import sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from common import *

tr, te = load()
y = tr[TARGET].values
fl = folds(y)[:2]

def cv_lgb(X, params, rounds=5000, cats=CATS):
    s = []
    for a, b in fl:
        m = lgb.train(params, lgb.Dataset(X.iloc[a], y[a], categorical_feature=cats), rounds,
                      valid_sets=[lgb.Dataset(X.iloc[b], y[b], categorical_feature=cats)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        s.append(roc_auc_score(y[b], m.predict(X.iloc[b], num_iteration=m.best_iteration)))
    return np.mean(s), m.best_iteration

def cv_sk(model, X):
    s = []
    for a, b in fl:
        model.fit(X.iloc[a], y[a]); s.append(roc_auc_score(y[b], model.predict_proba(X.iloc[b])[:, 1]))
    return np.mean(s)

exp = sys.argv[1]
t = time.time()
if exp == "shallow":
    for nl, lr, mcs in [(7, 0.03, 200), (15, 0.03, 300), (31, 0.02, 500)]:
        p = dict(objective="binary", metric="auc", learning_rate=lr, num_leaves=nl, min_child_samples=mcs,
                 feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1,
                 n_jobs=10, cat_smooth=50, max_bin=255)
        print("lgb", nl, lr, mcs, cv_lgb(tr[BASE], p), f"{time.time()-t:.0f}s", flush=True)
elif exp == "linear":
    ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), CATS + ["time_of_day_hour", "day_of_week", "cvv_retry_count", "prior_disputes", "txn_count_last_24h"]),
                            ("sp", make_pipeline(StandardScaler(), SplineTransformer(n_knots=8, degree=3)),
                             [c for c in NUMS if c not in ("time_of_day_hour", "day_of_week")]),
                            ("b", "passthrough", BOOLS)])
    print("spline-LR", cv_sk(make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000)), tr[BASE]), f"{time.time()-t:.0f}s")
elif exp == "linear_raw":
    ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), CATS),
                            ("sc", StandardScaler(), NUMS + BOOLS)])
    print("raw-LR", cv_sk(make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000)), tr[BASE]), f"{time.time()-t:.0f}s")
