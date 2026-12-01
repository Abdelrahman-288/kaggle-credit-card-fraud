# Predicting Credit Card Fraud: Kaggle Playground S6E11

My solution to [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11), a binary fraud-classification competition scored by ROC AUC.

## Result

| | AUC |
|---|---|
| Private leaderboard | **0.94948**, rank **162** (up 819 places from the public board) |
| Public leaderboard | 0.95279 |
| 5-fold CV of the final stack | 0.95251 |

I selected the final submissions by cross-validation, not by public score. Most of the public-board leaders had fitted to the public 20% split and dropped down on the private board.

## Approach

1. **Feature engineering** (`src/features.py`). Nested target encoding of each numeric feature: its exact value, integer part, decimal part, individual digits, categorical pairs, and binned interactions. The encoding uses an inner 5-fold split with smoothing 20. It also adds count encodings and fraud rates from the original dataset.
2. **Level-1 models** (`src/train_fe.py`, `lr_test.py`, `nn.py`, `cat_raw.py`):
   - XGBoost, LightGBM and CatBoost, using GPU where available.
   - Logistic regression on target-encoding logits with splines.
   - An MLP with periodic numeric embeddings.
   - CatBoost that treats raw numerics as categories.

   Every model uses the same 5-fold `StratifiedKFold(shuffle=True, random_state=42)`.
3. **Target-first GPT-2 language model** (`src/lm/lm_member.py`). This is a CC0 public script implementing Chris Deotte's recipe. GPT-2 learns to write a row after its label. Each row is then scored under both labels, and Bayes' rule turns the two scores into a fraud probability. Out-of-fold AUC 0.948.
4. **Stacking** (`src/stack_torch.py`). Each model's predictions are rank-transformed to normal quantiles. A logistic-regression stacker with an L2 penalty of 1e-4 then combines my models with about 280 public out-of-fold members shared by other competitors on Kaggle. It is fitted with LBFGS on the GPU and evaluated with a nested 5-fold split.

| Stage | CV AUC |
|---|---|
| LightGBM baseline | 0.94567 |
| + feature engineering and own-model blend | 0.95093 |
| + public out-of-fold members | 0.95191 |
| + GPU logistic stacker (292 members) | **0.95251** |

## Layout

```
src/common.py        paths, data loading, folds, saving out-of-fold/test predictions
src/features.py      cached per-fold target-encoded feature matrices
src/train_fe.py      GBDT / LR training on the features
src/stack_torch.py   final stacker
src/lm/              GPT-2 target-first member
```

The data is not included. Download it from Kaggle into `playground-series-s6e11/`, and put the original dataset in `original/`.

## Reproduce

Run everything from `src/`. A CUDA GPU is assumed for XGBoost, CatBoost, the MLP, the GPT-2 member and the stacker.

1. **Features.** Two cached feature sets are built once per fold:

   ```
   FEATDIR=features python features.py            # base set   -> *_fe members
   FEATDIR=feat_x EXTRA=1 python features.py      # + binned interactions -> *_x members
   ```

2. **Own models.** Each command writes `oof/<name>_oof.npy` and `oof/<name>_test.npy`. The names are the ones `stack_torch.py` expects:

   | Member | Command |
   |---|---|
   | `xgb4_x`, `lgb15_x`, `cat6_x` | `FEATDIR=feat_x python train_fe.py xgb4 xgb4_x 5 "cnt_g_,cnt_q_"` (same for `lgb15`, `cat6`) |
   | `xgb4_fe`, `lgb15_fe`, `cat6_fe` | `FEATDIR=features python train_fe.py xgb4 xgb4_fe 5` (same for `lgb15`, `cat6`) |
   | `lr_x3` | `FEATDIR=feat_x python lr_test.py cntspl 0.05 5`, then rename `lr_cntspl_0.05_*` to `lr_x3_*` |
   | `nn_x`, `nn_te` | `FEATDIR=feat_x python nn.py nn_x 5` and `FEATDIR=features python nn.py nn_te 5` |
   | `catraw6` | `python cat_raw.py catraw6 5 6` |

3. **GPT-2 member.** `python lm/lm_member.py run --folds 0,1,2,3,4` (about 5 hours on one GPU). Its per-fold log-likelihoods are turned into log-odds with the script's `bayes()` function and saved as `oof/pub_lms777_*`.

4. **Public members.** About 280 out-of-fold predictions shared by other competitors on Kaggle, saved as `oof/pub_<name>_oof.npy` and `_test.npy`. They come from these Kaggle datasets: `s6e11-34m-lm-oof-pack`, `s6e11-digit-te-shallow-trees-oof`, `s6e11-diverse-bpe-realmlp-tabm-oof-pack`, `s6e11-eleven-models-oof-0-951227`, `s6e11-fraud-gbdt-oof-and-test-predictions`, `s6e11-fraud-stack-oof-test-predictions`, `s6e11-golem-oof-library`, `s6e11-gpu-oof-members`, `s6e11-next2060-oof`, `s6e11-oof-bank`, `s6e11-oof-predictions`, `s6e11-own-oof-members`, `s6e11-realmlp-member`, `s6e11-target-first-gpt2-seed-2026`, `s6e11-target-first-lm`. All use the same 5 folds as this repo. Converting them to the `pub_*` files was done by hand and is not scripted here.

5. **Stack.** `python stack_torch.py 1e-4 0 0 --out blend_v5` prints the nested CV AUC and writes `subs/blend_v5.csv`.

`blend.py`, `stack2.py`, `stack3.py`, `quick*.py`, `fe_test.py`, `wide_lm.py` and `lgb_base.py` are earlier experiments, kept for reference.
