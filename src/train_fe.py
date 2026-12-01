"""Train a model on cached FE folds. Usage: train_fe.py <model> <name> [nfolds] [drop_prefixes]"""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import *
from features import get

model, name = sys.argv[1], sys.argv[2]
nf = int(sys.argv[3]) if len(sys.argv) > 3 else 5
drop = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else []
tr = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=[TARGET]); y = tr[TARGET].values.astype(int)
te_ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])
fl = folds(y)
oof = np.zeros(len(y)); pred = np.zeros(len(te_ids)); t = time.time(); scores = []
for k in range(nf):
    a, b = fl[k]
    A, B, T, cols = get(k)
    keep = [i for i, c in enumerate(cols) if not any(c.startswith(d) for d in drop)]
    A, B, T = A[:, keep], B[:, keep], T[:, keep]; cols = [cols[i] for i in keep]
    cat_idx = [i for i, c in enumerate(cols) if c in CATS]
    if model.startswith("xgb"):
        import xgboost as xgb
        depth = int(model[3:] or 5)
        p = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda",
                 learning_rate=0.02, max_depth=depth, min_child_weight=20, subsample=0.8,
                 colsample_bytree=0.4, reg_lambda=5, reg_alpha=1, max_bin=256, seed=k)
        da, db = xgb.DMatrix(A, y[a]), xgb.DMatrix(B, y[b])
        m = xgb.train(p, da, 20000, evals=[(db, "v")], early_stopping_rounds=500, verbose_eval=False)
        it = (0, m.best_iteration + 1)
        ob = m.predict(db, iteration_range=it); ot = m.predict(xgb.DMatrix(T), iteration_range=it); bi = m.best_iteration
    elif model.startswith("lgb"):
        import lightgbm as lgb
        nl = int(model[3:] or 15)
        p = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=nl, min_child_samples=200,
                 feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                 n_jobs=10, cat_smooth=50, seed=k)
        m = lgb.train(p, lgb.Dataset(A, y[a], categorical_feature=cat_idx), 20000,
                      valid_sets=[lgb.Dataset(B, y[b], categorical_feature=cat_idx)],
                      callbacks=[lgb.early_stopping(500, verbose=False)])
        ob = m.predict(B, num_iteration=m.best_iteration); ot = m.predict(T, num_iteration=m.best_iteration); bi = m.best_iteration
    elif model.startswith("cat"):
        from catboost import CatBoostClassifier
        depth = int(model[3:] or 6)
        m = CatBoostClassifier(iterations=20000, learning_rate=0.04, depth=depth, l2_leaf_reg=5,
                               eval_metric="AUC", task_type="GPU", border_count=254, od_type="Iter",
                               od_wait=600, verbose=0, random_seed=k)
        m.fit(A, y[a], eval_set=(B, y[b]))
        ob = m.predict_proba(B)[:, 1]; ot = m.predict_proba(T)[:, 1]; bi = m.best_iteration_
    elif model == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        num = [i for i, c in enumerate(cols) if c not in CATS]
        def tf(X, fit=False):
            Z = X[:, num].copy()
            Z = np.where(np.char.startswith(np.array(cols)[num], "te_") | np.char.startswith(np.array(cols)[num], "orig_"),
                         np.log(np.clip(Z, 1e-4, 1 - 1e-4) / (1 - np.clip(Z, 1e-4, 1 - 1e-4))), np.log1p(np.abs(Z)) * np.sign(Z))
            if fit: tf.sc = StandardScaler().fit(Z); tf.oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X[:, cat_idx])
            return np.hstack([tf.sc.transform(Z), tf.oh.transform(X[:, cat_idx])])
        m = LogisticRegression(C=0.05, max_iter=3000).fit(tf(A, True), y[a])
        ob = m.predict_proba(tf(B))[:, 1]; ot = m.predict_proba(tf(T))[:, 1]; bi = 0
    oof[b] = ob; pred += ot / nf
    s = roc_auc_score(y[b], ob); scores.append(s)
    print(k, bi, round(s, 5), f"{time.time()-t:.0f}s", flush=True)
print(name, "mean fold AUC", round(np.mean(scores), 5), np.round(scores, 5))
if nf == 5:
    save(name, oof, pred, y)
