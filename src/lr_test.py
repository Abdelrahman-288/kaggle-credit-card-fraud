"""Explore linear-model variants on 2 folds."""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from common import *
from features import get

y = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=[TARGET])[TARGET].values.astype(int)
fl = folds(y)
LOW = ["txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes"]


def design(X, cols, fit, st, variant):
    cols = np.array(cols)
    is_te = np.char.startswith(cols, "te_") | np.char.startswith(cols, "orig_")
    is_cnt = np.char.startswith(cols, "cnt_")
    is_cat = np.isin(cols, CATS + LOW)
    is_num = np.isin(cols, NUMS + BOOLS + ["amt_bal", "n_flags", "risk_x_cvv"])
    parts = []
    T = np.clip(X[:, is_te], 1e-4, 1 - 1e-4); T = np.log(T / (1 - T)); parts.append(("te", T))
    if "cnt" in variant: parts.append(("cnt", np.log1p(X[:, is_cnt])))
    N = X[:, is_num]; N = np.sign(N) * np.log1p(np.abs(N)); parts.append(("num", N))
    if fit:
        st["sc"] = {n: StandardScaler().fit(P) for n, P in parts}
        st["oh"] = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X[:, is_cat])
        if "spl" in variant: st["spl"] = SplineTransformer(n_knots=6, degree=3).fit(st["sc"]["num"].transform(N))
    out = [st["sc"][n].transform(P) for n, P in parts] + [st["oh"].transform(X[:, is_cat])]
    if "spl" in variant: out.append(st["spl"].transform(st["sc"]["num"].transform(N)))
    Z = np.hstack(out)
    if "inter" in variant:  # pairwise products of top TE logits
        top = st["sc"]["te"].transform(T)[:, :]
        if fit:
            st["top"] = np.argsort(-np.abs(np.corrcoef(np.c_[top[:20000], st["y"][:20000]].T)[-1, :-1]))[:12]
        tt = top[:, st["top"]]
        Z = np.hstack([Z] + [ (tt[:, i] * tt[:, j])[:, None] for i in range(12) for j in range(i + 1, 12)])
    return Z.astype(np.float32)


if __name__ == "__main__":
  variant, C = sys.argv[1], float(sys.argv[2])
  nf = int(sys.argv[3]) if len(sys.argv) > 3 else 2
  t = time.time(); s = []
  oof = np.zeros(len(y)); pred = 0
  for k in range(nf):
      a, b = fl[k]; A, B, T, cols = get(k); st = {"y": y[a]}
      m = LogisticRegression(C=C, max_iter=5000).fit(design(A, cols, True, st, variant), y[a])
      oof[b] = m.predict_proba(design(B, cols, False, st, variant))[:, 1]
      pred = pred + m.predict_proba(design(T, cols, False, st, variant))[:, 1] / nf
      s.append(roc_auc_score(y[b], oof[b]))
  print(variant, C, round(np.mean(s), 5), np.round(s, 5), f"{time.time()-t:.0f}s", flush=True)
  if nf == 5:
      save(f"lr_{variant}_{C}", oof, pred, y)
