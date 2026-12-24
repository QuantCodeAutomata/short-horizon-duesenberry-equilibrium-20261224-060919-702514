import numpy as np
import pandas as pd
import pytest

from src import config, empirical


def test_premium_statistics_known_values():
    equity = np.array([0.10, -0.05, 0.20, 0.03])
    bill = np.array([0.01, 0.02, 0.00, 0.01])
    stats = empirical.premium_statistics(equity, bill, 1, empirical.ARITHMETIC)
    assert stats["ep"] == pytest.approx(np.mean(equity - bill))
    assert stats["sigma_equity"] == pytest.approx(np.std(equity, ddof=1))
    assert stats["hat_ep"] == pytest.approx(stats["sigma_equity"] ** 2)
    assert stats["theta"] == pytest.approx(stats["ep"] / stats["sigma_equity"])


def test_log_convention_annualizes_quarterly_moments():
    equity = np.expm1(np.array([0.02, -0.01, 0.05, 0.00]))
    bill = np.expm1(np.full(4, 0.005))
    stats = empirical.premium_statistics(equity, bill, 4, empirical.LOG)
    assert stats["ep"] == pytest.approx(4 * (0.015 - 0.005))
    assert stats["sigma_equity"] == pytest.approx(2 * np.std([0.02, -0.01, 0.05, 0.0], ddof=1))


def test_premium_statistics_rejects_single_observation():
    with pytest.raises(ValueError):
        empirical.premium_statistics(np.array([0.1]), np.array([0.0]), 1, empirical.ARITHMETIC)


def test_jst_real_returns_use_previous_year_cpi():
    jst = pd.DataFrame({"eq_tr": [0.0, 0.21], "bill_rate": [0.0, 0.10], "cpi": [100.0, 110.0]},
                       index=[2000, 2001])
    real = empirical.annual_real_returns_jst(jst, 2000, 2001)
    assert list(real.index) == [2001]
    assert real.loc[2001, "equity"] == pytest.approx(0.10)
    assert real.loc[2001, "bill"] == pytest.approx(0.0)


def test_quarterly_returns_compound_months_and_lag_free_bill():
    months = pd.period_range("1950-01", "1950-09", freq="M")
    french = pd.DataFrame({"market": 0.01, "bill": 0.0}, index=months)
    tbill = pd.Series(4.0, index=months.to_timestamp())
    cpi = pd.Series(100.0, index=months.to_timestamp())
    frame = empirical.quarterly_real_returns(french, tbill, cpi, 1950, 1950)
    assert len(frame) == 2  # first quarter has no preceding quarter-end CPI
    assert frame["equity"].iloc[0] == pytest.approx(1.01**3 - 1)
    assert frame["bill"].iloc[0] == pytest.approx(1.04**0.25 - 1)


def test_rate_formulas_match_remark_values():
    nominal = empirical.constant_impatience_rate(0.0555, 0.012, 0.0124)
    assert nominal == pytest.approx(0.0673, abs=5e-4)
    het = empirical.heterogeneous_rate(0.0555, 0.012, 0.0238)
    assert het == pytest.approx(0.0437)
    assert het < nominal


def test_consumption_moments_of_constant_growth():
    level = pd.Series(np.exp(0.02 * np.arange(10)))
    moments = empirical.consumption_moments(level, 1)
    assert moments["b_c"] == pytest.approx(0.02)
    assert moments["sigma_c"] == pytest.approx(0.0, abs=1e-12)


def test_implied_impatience_volatility_sign():
    result = empirical.implied_impatience_volatility(0.0124, 0.35)
    assert result["sigma_minus_d_eta"] < 0 and result["covariation_c_d_eta"] < 0


@pytest.mark.parametrize("correlation", config.E5_CORRELATIONS)
def test_required_labor_volatility_reaches_target(correlation):
    target, equity, share = 0.35, 0.17, 2.0 / 3.0
    labor = empirical.required_labor_volatility(target, equity, share, correlation)
    a, b = share * labor, (1 - share) * equity
    assert np.sqrt(a**2 + b**2 + 2 * correlation * a * b) == pytest.approx(target)


def test_required_labor_volatility_without_root_is_nan():
    assert np.isnan(empirical.required_labor_volatility(0.01, 0.2, 0.5, 0.0))


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    returns = pd.DataFrame({"equity": rng.normal(0.07, 0.18, 100),
                            "bill": rng.normal(0.01, 0.02, 100)})
    point = empirical.premium_statistics(returns["equity"], returns["bill"], 1, "arithmetic")
    bounds = empirical.bootstrap_intervals(returns, 1, "arithmetic", 500, 1)
    for name in ("sigma_equity", "ep", "theta"):
        assert bounds[f"{name}_lo"] < point[name] < bounds[f"{name}_hi"]


def test_verdict_thresholds():
    assert empirical.verdict_value(1.05, 1.0) == "reproduced"
    assert empirical.verdict_value(1.3, 1.0) == "partially reproduced"
    assert empirical.verdict_value(-1.0, 1.0) == "not reproduced"
    assert empirical.verdict_value(1.6, 1.0) == "not reproduced"


@pytest.mark.market_data
def test_postwar_premium_exceeds_proxy_on_data(macro_slice):
    returns = empirical.quarterly_real_returns(
        macro_slice["french"], macro_slice["tbill"], macro_slice["cpi"], 1970, 1996)
    assert returns.index.year.min() >= 1970 and returns.index.year.max() <= 1996
    assert len(returns) == 108
    stats = empirical.premium_statistics(returns["equity"], returns["bill"], 4, "log")
    assert stats["ep"] > stats["hat_ep"] > 0
    jst = empirical.annual_real_returns_jst(macro_slice["jst"], 1963, 2015)
    assert len(jst) == 53
