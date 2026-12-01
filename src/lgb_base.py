import sys, time
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import *

tr, te = load()
y = tr[TARGET].values
X, Xt = tr[BASE], te[BASE]
oof = np.zeros(len(tr)); pred = np.zeros(len(te))
params = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
              min_child_samples=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, verbose=-1, n_jobs=10)
t = time.time()
for k, (a, b) in enumerate(folds(y)):
    dtr = lgb.Dataset(X.iloc[a], y[a], categorical_feature=CATS)
    dva = lgb.Dataset(X.iloc[b], y[b], categorical_feature=CATS)
    m = lgb.train(params, dtr, 5000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[b] = m.predict(X.iloc[b], num_iteration=m.best_iteration)
    pred += m.predict(Xt, num_iteration=m.best_iteration) / N_FOLDS
    print(k, m.best_iteration, round(roc_auc_score(y[b], oof[b]), 5), f"{time.time()-t:.0f}s", flush=True)
save("lgb_base", oof, pred, y)
imp = sorted(zip(m.feature_importance("gain"), BASE), reverse=True)
for g, f in imp: print(f"{f:32s}{g:12.0f}")
write_sub("lgb_base", pred, te)
