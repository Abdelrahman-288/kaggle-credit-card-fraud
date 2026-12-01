"""Stage 2: LR stack margin -> shallow LightGBM with init_score on (stack members + raw features).
Fully nested: for each outer fold, the LR stack margin for the training part is itself
produced by inner CV, so the booster never sees in-sample LR margins.
Usage: stack3.py tag [C] [--out name]"""
import sys, glob
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import *

args = sys.argv[1:]
out = args[args.index("--out") + 1] if "--out" in args else None
tag = args[0]; C = float(args[1]) if len(args) > 1 and not args[1].startswith("--") else 0.01
OWN = "xgb4_x lr_x3 cat6_x lgb15_x nn_x xgb4_fe catraw6 cat6_fe lgb15_fe nn_te".split()
PUB = sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(OOF, "pub_*_oof.npy")))
names = OWN + PUB
tr, te = load(); y = tr[TARGET].values
q = lambda v: norm.ppf((rankdata(v) - 0.5) / len(v))
O = np.column_stack([q(np.load(f"{OOF}/{n}_oof.npy")) for n in names]).astype(np.float32)
T = np.column_stack([q(np.load(f"{OOF}/{n}_test.npy")) for n in names]).astype(np.float32)
RAW = BASE
fl = folds(y)


def lr_margin(Xa, ya, Xb_list):
    m = LogisticRegression(C=C, max_iter=2000).fit(Xa, ya)
    return [X @ m.coef_[0] + m.intercept_[0] for X in Xb_list]


P = dict(objective="binary", metric="auc", learning_rate=0.01, num_leaves=4, min_child_samples=1000,
         feature_fraction=0.3, bagging_fraction=0.7, bagging_freq=1, lambda_l2=50, verbose=-1, n_jobs=10)
s_lr = np.zeros(len(y)); s = np.zeros(len(y)); pt = np.zeros(len(te)); its = []
for k, (a, b) in enumerate(fl):
    # inner-CV LR margins for the training part
    ma = np.zeros(len(a))
    for i1, i2 in StratifiedKFold(4, shuffle=True, random_state=7 + k).split(a, y[a]):
        ma[i2] = lr_margin(O[a][i1], y[a][i1], [O[a][i2]])[0]
    mb, mt = lr_margin(O[a], y[a], [O[b], T])
    s_lr[b] = mb
    XA = np.hstack([O[a], tr[RAW].values[a]]); XB = np.hstack([O[b], tr[RAW].values[b]]); XT = np.hstack([T, te[RAW].values])
    # early stopping on a slice of the training part (not on the scored fold)
    idx = np.random.RandomState(k).permutation(len(a)); cut = int(len(a) * 0.85)
    i1, i2 = idx[:cut], idx[cut:]
    m = lgb.train(P, lgb.Dataset(XA[i1], y[a][i1], init_score=ma[i1]), 3000,
                  valid_sets=[lgb.Dataset(XA[i2], y[a][i2], init_score=ma[i2])],
                  callbacks=[lgb.early_stopping(300, verbose=False)])
    s[b] = mb + m.predict(XB, num_iteration=m.best_iteration, raw_score=True)
    pt += rankdata(mt + m.predict(XT, num_iteration=m.best_iteration, raw_score=True)) / 5
    its.append(m.best_iteration)
    print(k, m.best_iteration, round(roc_auc_score(y[b], mb), 5), "->", round(roc_auc_score(y[b], s[b]), 5), flush=True)
print(tag, "LR", round(roc_auc_score(y, s_lr), 5), "LR+booster", round(roc_auc_score(y, s), 5), its)
np.save(f"{OOF}/st3_{tag}_oof.npy", s); np.save(f"{OOF}/st3_{tag}_test.npy", pt)
if out:
    write_sub(out, rankdata(pt) / len(pt), te)
