"""Optimal policy (Theorem 3.8) and rolling construction (Theorem 4.2)."""

import numpy as np
import pytest

from data.generate_synthetic import brownian_increments, discrete_population
from src import config, market, policy, rolling
from src.numerics import cumulative_sum


@pytest.fixture(scope="module")
def paths() -> tuple:
    dt = 2.0**-10
    t = np.arange(2**10 + 1) * dt
    dw = brownian_increments(3, 50, 2**10, 1, dt)[..., 0]
    return t, dw, cumulative_sum(dw)


def test_inverse_marginals_and_time_consistency() -> None:
    for alpha, beta in config.E2_PREFERENCES:
        assert policy.symbolic_time_consistency(alpha, beta) == 0
        closed = policy.inverse_marginal1(1.0, 0.7, alpha, beta)
        assert policy.inverse_marginal_numeric(1.0, 0.7, alpha, beta, False) == pytest.approx(closed)
        closed = policy.inverse_marginal2(1.0, 0.7, alpha, beta)
        assert policy.inverse_marginal_numeric(1.0, 0.7, alpha, beta, True) == pytest.approx(closed)


def test_candidate_attains_dual_value_and_beats_alternatives() -> None:
    for horizon in (0.5, 20.0):
        best = policy.proportional_value(horizon, 1.0, 1.0, 0.5, 0.1)
        assert best * 2.0**0.5 == pytest.approx(policy.dual_value(2.0, horizon, 0.5, 0.1))
        for stock, consumption in config.E2_PROPORTIONAL:
            assert policy.proportional_value(horizon, stock, consumption, 0.5, 0.1) < best


@pytest.mark.parametrize("kind", market.ENDOWMENT_KINDS)
def test_financing_and_deflated_identities(paths: tuple, kind: str) -> None:
    t, dw, w = paths
    time = t[:, None]
    H = market.state_price(time, w)
    Q, L, varpi = market.endowment(kind, time, H, np.array(0.5))
    xi, c, pi = policy.consumption_policy(
        H, L, varpi, np.array(1.0), 0.3 * time, np.array(0.3), market.smooth_market_kappa())
    assert np.all(xi - L > 0)
    assert np.abs(market.financing_residual(time, dw, xi, c, Q, pi)).max() < 0.05
    assert np.abs(market.deflated_residual(time, dw, H, xi, c, Q, pi)).max() < 0.05


def test_bond_adjusted_strategies_satisfy_budget(paths: tuple) -> None:
    t, _, w = paths
    for scale in (0.5, 1.5):
        Hc, Hw = policy.bond_adjusted_account(t, w, lambda s: np.full_like(s, scale), 0.4)
        assert np.all(Hw >= 0) and np.all(Hc >= 0)
        _, budget = policy.path_utility_and_budget(t, Hc, Hw, 0.5, 0.1)
        assert budget.mean() == pytest.approx(1.0, abs=0.05)


def test_rolling_recursion_converges(paths: tuple) -> None:
    t, _, w = paths
    types, weights = discrete_population(config.TYPES, config.TYPE_WEIGHTS)
    wealth = np.asarray(config.TYPE_WEALTH)
    limit = rolling.limit_processes(t, w, types[:, 0], wealth)
    coarse = rolling.convergence_errors(t, limit, wealth, 128)
    fine = rolling.convergence_errors(t, limit, wealth, 8)
    for name in ("account_rel", "consumption_rel", "discount_factor_abs"):
        assert fine[name].mean() < coarse[name].mean(), name
    exact = rolling.convergence_errors(t, limit, wealth, 1)
    assert exact["account_rel"].max() < 1e-3
    identities = rolling.aggregate_identities(t, limit, weights, wealth)
    assert identities["wealth_identity"].max() < 1e-12
    assert identities["loading_vs_consumption"].max() < 1e-12
    assert identities["eta_max_increase"].max() < 0


@pytest.mark.parametrize("multiple", [1.0, 2.0])
def test_deterministic_budget_is_exact_after_bias_removal(multiple: float) -> None:
    t = np.linspace(0.0, 20.0, 201)
    Hc, Hw = policy.proportional_account(t[:, None], np.zeros((t.size, 1)), 1.0, multiple, 0.4)
    _, budget = policy.path_utility_and_budget(t, Hc, Hw, 0.5, 0.1)
    assert budget[0] > 1.0
    assert budget[0] - policy.budget_quadrature_bias(t, multiple * 0.4) == pytest.approx(1.0, abs=1e-12)
