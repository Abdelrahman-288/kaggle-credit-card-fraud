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
