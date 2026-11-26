"""Survival analysis on the subscriber table: censoring, Kaplan-Meier, Cox, and a time-varying fix."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test

from tenure.data import TRUE_LOG_HR

COVARIATES = list(TRUE_LOG_HR) + ["financed_device"]


def naive_vs_km(df: pd.DataFrame) -> dict:
    """Ways people estimate 'typical tenure' from a customer table, against the true median."""
    km = KaplanMeierFitter().fit(df.observed_months, df.churned)
    return {
        "mean_tenure_of_churned_only": round(df.loc[df.churned, "observed_months"].mean(), 1),
        "mean_observed_months_all": round(df.observed_months.mean(), 1),
        "km_median": float(km.median_survival_time_),
        "true_median": float(np.median(df.true_tenure)),
        "km_survival_12m": round(float(km.predict(12)), 3),
        "true_survival_12m": round(float((df.true_tenure > 12).mean()), 3),
    }


def km_by(df: pd.DataFrame, col: str, at=(6, 12, 24, 30, 48)) -> tuple[pd.DataFrame, float]:
    rows = {}
    for val, g in df.groupby(col):
        km = KaplanMeierFitter().fit(g.observed_months, g.churned)
        rows[f"{col}={val}"] = [round(float(km.predict(t)), 3) for t in at]
    a, b = df[df[col]], df[~df[col]]
    p = logrank_test(a.observed_months, b.observed_months, a.churned, b.churned).p_value
    return pd.DataFrame(rows, index=[f"S({t})" for t in at]).T, p


def cox(df: pd.DataFrame) -> tuple[CoxPHFitter, pd.DataFrame]:
    data = df[COVARIATES + ["observed_months", "churned"]].astype(float)
    cph = CoxPHFitter().fit(data, duration_col="observed_months", event_col="churned")
    s = cph.summary[["coef", "coef lower 95%", "coef upper 95%", "p"]].copy()
    s["true_coef"] = [TRUE_LOG_HR.get(c, np.nan) for c in s.index]
    return cph, s.round(3)


def ph_check(cph: CoxPHFitter, df: pd.DataFrame) -> pd.DataFrame:
    data = df[COVARIATES + ["observed_months", "churned"]].astype(float)
    res = proportional_hazard_test(cph, data, time_transform="rank")
    return res.summary[["test_statistic", "p"]].round(4)


def to_episodes(df: pd.DataFrame) -> pd.DataFrame:
    """Split each financed subscriber's history at months 24 and 27 so the financing effect can change."""
    rows = []
    for r in df.itertuples():
        cuts = [0, 24, 27, r.observed_months] if r.financed_device else [0, r.observed_months]
        cuts = sorted({c for c in cuts if c <= r.observed_months})
        for start, stop in zip(cuts[:-1], cuts[1:]):
            rows.append({"sub_id": r.sub_id, "start": start, "stop": stop,
                         "churned": bool(r.churned and stop == r.observed_months),
                         "financed_locked": float(r.financed_device and stop <= 24),
                         "financed_payoff": float(r.financed_device and 24 < stop <= 27),
                         **{c: float(getattr(r, c)) for c in TRUE_LOG_HR}})
    return pd.DataFrame(rows)


def time_varying_cox(df: pd.DataFrame) -> pd.DataFrame:
    ep = to_episodes(df)
    ctv = CoxTimeVaryingFitter().fit(ep.drop(columns=[]), id_col="sub_id", event_col="churned",
                                     start_col="start", stop_col="stop")
    s = ctv.summary[["coef", "coef lower 95%", "coef upper 95%", "p"]].copy()
    truth = {**TRUE_LOG_HR, "financed_locked": float(np.log(0.25)), "financed_payoff": float(np.log(4.0))}
    s["true_coef"] = [truth.get(c, np.nan) for c in s.index]
    return s.round(3)
