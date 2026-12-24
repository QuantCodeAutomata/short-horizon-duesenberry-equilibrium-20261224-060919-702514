"""Properties of Examples 5.1, 5.3 and Remark 5.2 on a small Brownian sample."""

import numpy as np
import pytest

from data.generate_synthetic import brownian_increments
from src import config, parametrizations
from src.population import population_series, two_factor_economy

DT = 2.0**-6
N_PATHS = 6


@pytest.fixture(scope="module")
def sample() -> tuple:
    """Two-factor economy, one set of paths and its population series."""
    economy = two_factor_economy()
    steps = int(round(config.HORIZON_2D / DT))
    dw = brownian_increments((config.SEED, 90), N_PATHS, steps, 2, DT)
    return economy, dw, population_series(economy, dw, DT)


def checks_of(sample: tuple, case: str) -> dict:
    """Path diagnostics of one parametrization."""
    economy, dw, series = sample
    return parametrizations.path_checks(economy, series, dw, DT, case)


@pytest.mark.parametrize("case", [
    parametrizations.B_CASE, parametrizations.CHI_CASE,
    parametrizations.U_LINEAR, parametrizations.U_DECAYING,
])
def test_signs_bounds_and_clearing(sample: tuple, case: str) -> None:
    checks = checks_of(sample, case)
    assert np.all(checks["min_Q"] >= 0)
    assert np.all(checks["max_L"] <= 0)
    assert np.all(checks["min_P"] > 0)
    assert np.all(checks["max_int_y_chi"] < 1)
    assert np.all(checks["max_int_y_u"] < 1)
    assert checks["H0_error"].max() < 1e-12
    assert checks["commodity"].max() < 1e-12
    assert checks["money"].max() < 1e-12
    assert checks["constancy_HL_minus_int_HQ_rel"].max() < 1e-4
    assert checks["min_uSigmaI_plus_vSigmaGamma"].min() > 0


def test_no_labor_income_gives_zero_endowment(sample: tuple) -> None:
    economy, dw, series = sample
    times = np.arange(dw.shape[0] + 1) * DT
    fields = parametrizations.build_fields(economy, series, times, parametrizations.NO_LABOR)
    values = parametrizations.subsistence_fields(economy, series, fields)
    assert np.all(values["Q"] == 0)
    assert np.all(values["L"] == 0)


def test_u_primitive_has_nonnegative_decreasing_chi(sample: tuple) -> None:
    checks = checks_of(sample, parametrizations.U_DECAYING)
    assert np.all(checks["min_chi"] >= 0)
    assert np.all(checks["max_dchi_dt"] <= 0)
    assert checks["u_identity_residual"].max() < 1e-3


def test_volatilities_of_price_and_state_price_agree(sample: tuple) -> None:
    checks = checks_of(sample, parametrizations.B_CASE)
    assert checks["kappa_minus_one_abs"].max() < 1e-12
    assert np.all(checks["sigma_minus_theta"] < checks["sigma_rmse"])
