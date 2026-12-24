"""Properties of the equilibrium construction (Theorem 4.6, Examples 5.1 and 5.3)."""

import numpy as np
import pytest

from data.generate_synthetic import brownian_increments, coarsen
from src import equilibrium, population

DT = 2.0**-8
FINE_STEPS = 256  # horizon 1 year


@pytest.fixture(scope="module", params=["one_factor", "two_factor"])
def setup(request):
    builder = {"one_factor": population.one_factor_economy,
               "two_factor": population.two_factor_economy}[request.param]
    economy = builder()
    dw = brownian_increments(7, 8, FINE_STEPS, economy.diffusion.shape[1], DT)
    series = population.population_series(economy, dw, DT)
    times = np.arange(FINE_STEPS + 1) * DT
    share = 0.4 * np.exp(-0.1 * times)[:, None]
    return economy, dw, series, equilibrium.coefficients(series, share, -0.1 * share)


def test_wealth_satisfies_compatibility_condition(setup):
    economy = setup[0]
    lhs = np.sum(economy.weights * economy.wealth * economy.impatience.value(economy.points))
    rhs = np.sum(economy.weights * economy.income.value(economy.points))
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_eta_decreases_and_loading_is_its_derivative(setup):
    series = setup[2]
    assert np.all(np.diff(series["eta"], axis=0) < 0)
    numerical = -np.diff(series["eta"], axis=0) / DT
    midpoint = 0.5 * (series["loading"][1:] + series["loading"][:-1])
    np.testing.assert_allclose(numerical, midpoint, rtol=2e-3)


def test_state_price_starts_at_one_and_price_is_positive(setup):
    eq = setup[3]
    np.testing.assert_allclose(eq["H"][0], 1.0, rtol=1e-12)
    assert np.all(eq["H"] > 0) and np.all(eq["P"] > 0)
    assert np.all(eq["L"] < 0) and np.all(eq["Q"] >= 0)


def test_no_state_tame_arbitrage_identity(setup):
    eq = setup[3]
    assert np.abs(eq["no_arbitrage"]).max() < 1e-12


def test_three_markets_clear(setup):
    _, dw, series, eq = setup
    residuals = equilibrium.clearing_residuals(series, eq, dw, 16, DT)
    assert residuals["commodity"].max() < 1e-12
    assert residuals["money"].max() < 1e-12
    assert residuals["stock"].max() < 1e-4


def test_ito_coefficients_reconstruct_prices_and_error_shrinks(setup):
    economy = setup[0]
    n = economy.diffusion.shape[1]
    fine = brownian_increments(3, 8, 1024, n, 2.0**-10)
    errors = []
    for factor in (16, 1):
        dw, dt = coarsen(fine, factor), factor * 2.0**-10
        series = population.population_series(economy, dw, dt)
        eq = equilibrium.coefficients(series, np.zeros((1, 1)), np.zeros((1, 1)))
        errors.append(equilibrium.reconstruction_error(
            eq["P"], eq["b"], eq["sigma"], dw, dt).mean())
    assert errors[1] < 0.5 * errors[0]
    assert errors[1] < 2e-3


def test_realized_volatility_approaches_exact_formula(setup):
    _, dw, series, eq = setup
    checks = equilibrium.volatility_checks(series, eq, dw, 16, DT)
    assert checks["sigma_rmse"].mean() < 1.0
    assert checks["sigma_minus_theta"].mean() < 0.1
