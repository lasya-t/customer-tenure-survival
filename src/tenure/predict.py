"""Predict 'will this subscriber churn within 12 months?' three ways, scored against the true outcome."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from tenure.analysis import COVARIATES

HORIZON = 12


def split(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = np.random.default_rng(seed).permutation(len(df))
    cut = int(0.7 * len(df))
    return df.iloc[idx[:cut]], df.iloc[idx[cut:]]


def compare(df: pd.DataFrame) -> pd.DataFrame:
    train, test = split(df)
    X_tr, X_te = train[COVARIATES].astype(float), test[COVARIATES].astype(float)
    truth = (test.true_tenure <= HORIZON).astype(int)  # known only because the data is simulated
    preds = {}

    cph = CoxPHFitter().fit(pd.concat([X_tr, train[["observed_months", "churned"]].astype(float)], axis=1),
                            "observed_months", "churned")
    preds["cox: 1 - S(12)"] = 1 - cph.predict_survival_function(X_te, times=[HORIZON]).T[HORIZON].to_numpy()

    # mistake 1: 'churned' as the label, ignoring how long each customer was watched
    lr = LogisticRegression(max_iter=1000).fit(X_tr, train.churned)
    preds["logistic, label = ever churned in data"] = lr.predict_proba(X_te)[:, 1]

    # mistake 2: churned within 12 observed months, counting customers watched < 12 months as stayers
    y2 = (train.churned & (train.observed_months <= HORIZON)).astype(int)
    preds["logistic, short follow-up counted as stayed"] = LogisticRegression(max_iter=1000).fit(X_tr, y2) \
        .predict_proba(X_te)[:, 1]

    # mistake 3 (subtler): drop customers whose 12-month outcome isn't known yet. Early churners are always
    # kept, but recent joiners who are still here are dropped, so churn is over-represented
    known = (train.observed_months >= HORIZON) | train.churned
    y3 = (train.churned & (train.observed_months <= HORIZON))[known].astype(int)
    preds["logistic, drop customers without 12 months"] = LogisticRegression(max_iter=1000).fit(X_tr[known], y3) \
        .predict_proba(X_te)[:, 1]

    rows = []
    for name, p in preds.items():
        rows.append({"model": name, "auc": round(roc_auc_score(truth, p), 3),
                     "brier": round(brier_score_loss(truth, p), 4),
                     "mean_predicted": round(float(np.mean(p)), 3), "actual_rate": round(float(truth.mean()), 3)})
    return pd.DataFrame(rows)
