"""Flow, cocycle and aggregation identities (Section 2)."""

import numpy as np
import pytest

from data.generate_synthetic import box_grid_population, brownian_increments, coarsen
from src import aggregation as ag
from src.flows import segment_increments
from src.numerics import convergence_order, cumulative_trapezoid, window_sums

DT = 2.0**-10


@pytest.fixture(scope="module")
def setup() -> tuple:
    points, weights = box_grid_population(3.0, 6)
    return brownian_increments(1, 4, 2**10, 2, DT), points, weights


def test_coarse_mesh_uses_the_same_brownian_path(setup: tuple) -> None:
    dw = setup[0]
    increments, steps = segment_increments(dw, 0, 1024, 16, DT)
    np.testing.assert_allclose(increments, coarsen(dw, 16))
    assert steps.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(window_sums(dw, 16), coarsen(dw, 16))


def test_quadrature_and_order_helpers() -> None:
    t = np.linspace(0.0, 1.0, 101)
    assert cumulative_trapezoid(t, 0.01)[-1] == pytest.approx(0.5)
    assert convergence_order([0.1, 0.01], [0.2, 0.02]) == pytest.approx(1.0)
    assert np.isnan(convergence_order([0.1, 0.01], [0.0, 0.0]))


def test_cocycles_exact_on_common_mesh_and_vanishing_off_mesh(setup: tuple) -> None:
    dw, points, weights = setup
    exact = ag.flow_cocycles(dw, 16, (0, 256, 768), points, weights, DT)
    for name in ("flow", "weight_cocycle", "kernel_cocycle", "measure_cocycle"):
        assert exact[name].max() < 1e-12, name
    coarse = ag.flow_cocycles(dw, 16, (0, 301, 768), points, weights, DT)
    fine = ag.flow_cocycles(dw, 2, (0, 301, 768), points, weights, DT)
    assert fine["weight_cocycle"].mean() < coarse["weight_cocycle"].mean()


def test_restart_identity(setup: tuple) -> None:
    dw, points, weights = setup
    assert ag.restart_identity(dw, 16, 256, 512, points, weights, DT).max() < 1e-12
    assert ag.restart_identity(dw, 16, 301, 512, points, weights, DT).max() < 1e-2


def test_aggregation_formula_and_covariation(setup: tuple) -> None:
    dw, points, weights = setup
    coarse = ag.aggregation_formula(dw, 16, points, weights, DT)
    fine = ag.aggregation_formula(dw, 1, points, weights, DT)
    assert fine["ito_residual"].mean() < coarse["ito_residual"].mean()
    assert fine["covariation_error"].mean() < coarse["covariation_error"].mean()
    assert coarse["ito_residual"].max() < 0.1 * coarse["stochastic_term"].max()


def test_aggregate_semimartingale_and_restart(setup: tuple) -> None:
    dw, points, weights = setup
    coarse = ag.aggregate_semimartingale(dw, 16, points, weights, DT)
    fine = ag.aggregate_semimartingale(dw, 1, points, weights, DT)
    assert fine["semimartingale_residual"].mean() < coarse["semimartingale_residual"].mean()
    assert coarse["drift_error"].max() < 1e-2 * coarse["drift_size"].max()
    assert ag.restarted_aggregate(dw, 16, 256, points, weights, DT).max() < 1e-12
