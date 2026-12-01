"""Build per-fold feature matrices with nested target encoding and cache them to disk.

For outer fold k: train part A gets inner-OOF target encodings; val part B and test get
encodings fit on all of A. Static features (counts, original-data stats) are fold-independent.
"""
import os, sys, time, itertools
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import *

FEAT = os.path.join(ROOT, os.environ.get("FEATDIR", "features"))
SMOOTH = float(os.environ.get("SMOOTH", 20)); INNER = int(os.environ.get("INNER", 5))
os.makedirs(FEAT, exist_ok=True)

FLOAT_DEC = {"amount_usd": 100, "hours_since_last_txn": 100, "distance_from_home_km": 100,
             "account_balance_usd": 100, "velocity_score": 10, "merchant_risk_score": 10}
PAIRS = [("auth_method", "cvv_retry_count"), ("auth_method", "merchant_category"),
         ("merchant_category", "channel"), ("channel", "device_type"), ("auth_method", "channel"),
         ("merchant_category", "card_type"), ("device_type", "auth_method"),
         ("cvv_retry_count", "merchant_category"), ("prior_disputes", "auth_method"),
         ("txn_count_last_24h", "auth_method")]


def load_orig(te_cols):
    o = pd.read_csv(os.path.join(ROOT, "original", "credit_card_fraud_2026.csv"))
    for c in BOOLS:
        o[c] = o[c].astype(str).str.lower().isin(["true", "1"]).astype(np.int8)
    o[TARGET] = o[TARGET].astype(int)
    return o


def keys(df):
    """String/int keys to target-encode."""
    K = {}
    for c in NUMS:
        K[f"x_{c}"] = df[c].values
        if c in FLOAT_DEC:
            s = FLOAT_DEC[c]
            iv = np.round(df[c].values * s).astype(np.int64)
            K[f"i_{c}"] = iv // s
            K[f"d_{c}"] = iv % s
            if s == 100:
                K[f"g_d1_{c}"] = (iv // 10) % 10
                K[f"g_d2_{c}"] = iv % 10
            K[f"g_u_{c}"] = (iv // s) % 10
            K[f"g_t_{c}"] = (iv // s // 10) % 10
        elif c not in ("time_of_day_hour", "day_of_week", "cvv_retry_count", "prior_disputes", "txn_count_last_24h"):
            K[f"g_u_{c}"] = df[c].values % 10
            K[f"g_t_{c}"] = df[c].values // 10
    for a, b in PAIRS:
        K[f"p_{a}__{b}"] = df[a].values.astype(np.int64) * 100000 + df[b].values.astype(np.int64)
    if os.environ.get("EXTRA"):
        bn = {"risk": (df.merchant_risk_score.values // 10).astype(np.int64),
              "vel": (df.velocity_score.values // 10).astype(np.int64),
              "amt": np.floor(np.log2(df.amount_usd.values + 1)).astype(np.int64),
              "age": (df.customer_age.values // 10).astype(np.int64),
              "hrs": np.floor(np.log2(df.hours_since_last_txn.values + 1)).astype(np.int64),
              "dist": (df.distance_from_home_km.values // 10).astype(np.int64)}
        ctx = {c: df[c].values.astype(np.int64) for c in CATS + BOOLS + ["cvv_retry_count", "txn_count_last_24h", "prior_disputes"]}
        sel = [("risk", "auth_method"), ("risk", "cvv_retry_count"), ("risk", "merchant_category"), ("risk", "channel"),
               ("vel", "auth_method"), ("vel", "cvv_retry_count"), ("vel", "txn_count_last_24h"), ("amt", "merchant_category"),
               ("amt", "auth_method"), ("age", "auth_method"), ("age", "merchant_category"), ("hrs", "txn_count_last_24h"),
               ("dist", "is_foreign_transaction"), ("risk", "is_new_merchant"), ("risk", "ip_country_mismatch"),
               ("vel", "used_vpn"), ("amt", "billing_shipping_mismatch"), ("risk", "vel")]
        if os.environ.get("EXTRA") == "2":  # full grid: every bin x every context column, plus bin x bin
            bk = list(bn)
            sel = [(u, v) for u in bk for v in ctx] + [(bk[i], bk[j]) for i in range(len(bk)) for j in range(i + 1, len(bk))]
        for u, v in sel:
            vv = bn[v] if v in bn else ctx[v]
            K[f"q_{u}__{v}"] = bn[u] * 100000 + vv
        K["q_auth_cvv_risk"] = ctx["auth_method"] * 10**6 + ctx["cvv_retry_count"] * 1000 + bn["risk"]
        K["q_flags"] = sum(ctx[b] << i for i, b in enumerate(BOOLS))
        K["q_chan_bill_ip"] = ctx["channel"] * 100 + ctx["billing_shipping_mismatch"] * 10 + ctx["ip_country_mismatch"]
    return K


def enc(fit_k, fit_y, app_k, prior, smooth=None):
    smooth = SMOOTH if smooth is None else smooth
    g = pd.DataFrame({"k": fit_k, "y": fit_y}).groupby("k")["y"].agg(["sum", "count"])
    v = (g["sum"] + prior * smooth) / (g["count"] + smooth)
    return pd.Series(app_k).map(v).fillna(prior).values.astype(np.float32)


def build():
    t = time.time()
    tr, te = load()
    y = tr[TARGET].values
    # categorical codes for original consistent with train
    raw_tr = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=CATS)
    o = load_orig(None)
    for c in CATS:
        cats = sorted(set(raw_tr[c].astype(str)) | set(pd.read_csv(os.path.join(DATA, "test.csv"), usecols=[c])[c].astype(str)))
        m = {v: i for i, v in enumerate(cats)}
        o[c] = o[c].astype(str).map(m).fillna(-1).astype(np.int16)

    Ktr, Kte, Ko = keys(tr), keys(te), keys(o)
    names = list(Ktr)

    # static features: base + counts over train+test + original-label stats
    static_tr, static_te, snames = [tr[BASE].values.astype(np.float32)], [te[BASE].values.astype(np.float32)], list(BASE)
    oprior = o[TARGET].mean()
    for n in names:
        allk = pd.Series(np.concatenate([Ktr[n], Kte[n]]))
        vc = allk.value_counts()
        static_tr.append(pd.Series(Ktr[n]).map(vc).values.astype(np.float32)[:, None])
        static_te.append(pd.Series(Kte[n]).map(vc).values.astype(np.float32)[:, None])
        snames.append(f"cnt_{n}")
        if n.startswith(("x_", "i_", "p_")):
            static_tr.append(enc(Ko[n], o[TARGET].values, Ktr[n], oprior, 10)[:, None])
            static_te.append(enc(Ko[n], o[TARGET].values, Kte[n], oprior, 10)[:, None])
            snames.append(f"orig_{n}")
    # simple numeric transforms
    for df, out in [(tr, static_tr), (te, static_te)]:
        out.append(np.c_[df.amount_usd / (df.account_balance_usd + 1), df[BOOLS].sum(1).values,
                         df.merchant_risk_score * df.cvv_retry_count].astype(np.float32))
    snames += ["amt_bal", "n_flags", "risk_x_cvv"]
    S_tr, S_te = np.hstack(static_tr), np.hstack(static_te)
    print("static", S_tr.shape, f"{time.time()-t:.0f}s", flush=True)

    fl = folds(y)
    for k, (a, b) in enumerate(fl):
        prior = y[a].mean()
        TA = np.zeros((len(a), len(names)), np.float32)
        TB = np.zeros((len(b), len(names)), np.float32)
        TT = np.zeros((len(te), len(names)), np.float32)
        inner = list(StratifiedKFold(INNER, shuffle=True, random_state=100 + k + 1000 * int(os.environ.get("TESEED", 0))).split(a, y[a]))
        for j, n in enumerate(names):
            ka = Ktr[n][a]
            for i1, i2 in inner:
                TA[i2, j] = enc(ka[i1], y[a][i1], ka[i2], prior)
            TB[:, j] = enc(ka, y[a], Ktr[n][b], prior)
            TT[:, j] = enc(ka, y[a], Kte[n], prior)
        np.save(os.path.join(FEAT, f"f{k}_A.npy"), np.hstack([S_tr[a], TA]))
        np.save(os.path.join(FEAT, f"f{k}_B.npy"), np.hstack([S_tr[b], TB]))
        np.save(os.path.join(FEAT, f"f{k}_T.npy"), np.hstack([S_te, TT]))
        print("fold", k, f"{time.time()-t:.0f}s", flush=True)
    cols = snames + [f"te_{n}" for n in names]
    pd.Series(cols).to_csv(os.path.join(FEAT, "cols.csv"), index=False)
    print("n features", len(cols))


def get(k):
    cols = pd.read_csv(os.path.join(FEAT, "cols.csv")).iloc[:, 0].tolist()
    return (np.load(os.path.join(FEAT, f"f{k}_A.npy")), np.load(os.path.join(FEAT, f"f{k}_B.npy")),
            np.load(os.path.join(FEAT, f"f{k}_T.npy")), cols)


if __name__ == "__main__":
    build()
