import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "playground-series-s6e11")
OOF = os.path.join(ROOT, "oof")
SUBS = os.path.join(ROOT, "subs")
TARGET = "is_fraud"
N_FOLDS = 5
SEED = 42

CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
        "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
        "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
BASE = NUMS + CATS + BOOLS


def load():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"))
    te = pd.read_csv(os.path.join(DATA, "test.csv"))
    for c in BOOLS:
        tr[c] = tr[c].astype(str).str.lower().eq("true").astype(np.int8)
        te[c] = te[c].astype(str).str.lower().eq("true").astype(np.int8)
    for c in CATS:
        cats = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))
        m = {v: i for i, v in enumerate(cats)}
        tr[c] = tr[c].astype(str).map(m).astype(np.int16)
        te[c] = te[c].astype(str).map(m).astype(np.int16)
    tr[TARGET] = tr[TARGET].astype(int)
    return tr, te


def folds(y):
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y)), y))


def save(name, oof, pred, y):
    auc = roc_auc_score(y, oof)
    np.save(os.path.join(OOF, f"{name}_oof.npy"), oof)
    np.save(os.path.join(OOF, f"{name}_test.npy"), pred)
    print(f"[{name}] OOF AUC = {auc:.5f}", flush=True)
    with open(os.path.join(OOF, "scores.txt"), "a") as f:
        f.write(f"{name}\t{auc:.5f}\n")
    return auc


def write_sub(name, pred, te):
    sub = pd.DataFrame({"id": te["id"], TARGET: pred})
    p = os.path.join(SUBS, f"{name}.csv")
    sub.to_csv(p, index=False)
    print("wrote", p)
