import sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from common import *

tr, te = load()
y = tr[TARGET].values
fl = folds(y)[:2]
exp = sys.argv[1]
t = time.time()

if exp == "cat":
    for depth in [4, 6]:
        s = []
        for a, b in fl:
            m = CatBoostClassifier(iterations=8000, learning_rate=0.05, depth=depth, l2_leaf_reg=5,
                                   eval_metric="AUC", task_type="GPU", border_count=254,
                                   od_type="Iter", od_wait=400, verbose=0, random_seed=0)
            m.fit(Pool(tr[BASE].iloc[a], y[a], cat_features=CATS), eval_set=Pool(tr[BASE].iloc[b], y[b], cat_features=CATS))
            s.append(roc_auc_score(y[b], m.predict_proba(tr[BASE].iloc[b])[:, 1]))
        print("cat depth", depth, np.mean(s), s, m.best_iteration_, f"{time.time()-t:.0f}s", flush=True)
elif exp == "lgbdepth":
    for md, nl, lr in [(2, 4, 0.05), (3, 8, 0.04)]:
        s = []
        for a, b in fl:
            p = dict(objective="binary", metric="auc", learning_rate=lr, num_leaves=nl, max_depth=md,
                     min_child_samples=200, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
                     lambda_l2=5, verbose=-1, n_jobs=8, cat_smooth=50)
            m = lgb.train(p, lgb.Dataset(tr[BASE].iloc[a], y[a], categorical_feature=CATS), 20000,
                          valid_sets=[lgb.Dataset(tr[BASE].iloc[b], y[b], categorical_feature=CATS)],
                          callbacks=[lgb.early_stopping(400, verbose=False)])
            s.append(roc_auc_score(y[b], m.predict(tr[BASE].iloc[b], num_iteration=m.best_iteration)))
        print("lgb depth", md, np.mean(s), s, m.best_iteration, f"{time.time()-t:.0f}s", flush=True)
