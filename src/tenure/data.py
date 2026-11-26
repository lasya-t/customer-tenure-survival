"""Subscriber lifetimes from a known hazard model, observed through a fixed cut-off date (so many are censored).

Monthly churn hazard = base(t) * exp(sum of effects). base(t) falls with tenure (new customers leave more).
Customers who financed a phone are locked in for 24 months and are much more likely to leave right after
the device is paid off; that bump breaks the proportional-hazards assumption on purpose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_LOG_HR = {"prepaid": 0.9, "autopay": -0.5, "family_plan": -0.4, "support_calls_90d": 0.25, "age_under_30": 0.3}


def make_subscribers(n: int = 12000, seed: int = 0, window_months: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "prepaid": rng.random(n) < 0.35,
        "autopay": rng.random(n) < 0.55,
        "family_plan": rng.random(n) < 0.3,
        "support_calls_90d": rng.poisson(0.8, n),
        "age_under_30": rng.random(n) < 0.3,
    })
    df["financed_device"] = (~df.prepaid) & (rng.random(n) < 0.5)
    lin = sum(TRUE_LOG_HR[c] * df[c].astype(float) for c in TRUE_LOG_HR)
    # join date spread over 5 years; observation ends at month 60
    joined = rng.integers(0, window_months, n)
    max_follow = window_months - joined
    tenure = np.full(n, np.nan)
    for i in range(n):
        for t in range(1, 121):
            base = 0.035 * t ** -0.35
            h = base * np.exp(lin.iloc[i])
            if df.financed_device.iloc[i]:
                h *= 0.25 if t <= 24 else (4.0 if t <= 27 else 1.0)  # locked in, then a wave of leavers
            if rng.random() < min(h, 0.95):
                tenure[i] = t
                break
        else:
            tenure[i] = 121
    df["true_tenure"] = tenure
    df["observed_months"] = np.minimum(tenure, max_follow)
    df["churned"] = tenure <= max_follow
    df = df[df.observed_months > 0].reset_index(drop=True)
    df.insert(0, "sub_id", [f"S{i:05d}" for i in range(len(df))])
    return df
