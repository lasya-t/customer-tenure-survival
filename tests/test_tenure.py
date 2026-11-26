import warnings

import numpy as np
import pytest

from tenure.analysis import cox, naive_vs_km, ph_check, time_varying_cox, to_episodes
from tenure.data import TRUE_LOG_HR, make_subscribers
from tenure.predict import compare

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def df():
    return make_subscribers(4000, seed=1)


def test_censoring_biases_the_naive_average(df):
    r = naive_vs_km(df)
    assert r["mean_tenure_of_churned_only"] < r["true_median"] / 2
    assert abs(r["km_survival_12m"] - r["true_survival_12m"]) < 0.03


def test_cox_recovers_true_hazard_ratios(df):
    _, s = cox(df)
    for c, true in TRUE_LOG_HR.items():
        assert abs(s.loc[c, "coef"] - true) < 0.2, c


def test_ph_test_flags_the_financing_effect(df):
    cph, _ = cox(df)
    assert ph_check(cph, df).loc["financed_device", "p"] < 0.001


def test_episodes_cover_each_subscriber_exactly(df):
    ep = to_episodes(df.head(200))
    span = ep.groupby("sub_id").apply(lambda g: (g.stop - g.start).sum(), include_groups=False)
    assert np.allclose(span.sort_index().to_numpy(), df.head(200).set_index("sub_id").observed_months.sort_index())
    assert ep.groupby("sub_id").churned.sum().max() <= 1


def test_time_varying_model_recovers_both_financing_phases(df):
    s = time_varying_cox(df)
    assert s.loc["financed_locked", "coef"] < -1 and s.loc["financed_payoff", "coef"] > 0.8


def test_wrong_label_is_miscalibrated_but_cox_is_not(df):
    r = compare(df).set_index("model")
    actual = r.actual_rate.iloc[0]
    assert abs(r.loc["cox: 1 - S(12)", "mean_predicted"] - actual) < 0.03
    assert r.loc["logistic, label = ever churned in data", "mean_predicted"] > actual + 0.08
