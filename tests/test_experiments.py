"""Integration tests: every experiment workflow on a reduced configuration."""

import json
from pathlib import Path

import pandas as pd
import pytest

from exp import (exp1_flow_aggregation, exp2_optimal_policy, exp3_rolling_limit,
                 exp4_existence, exp5_premium_puzzles)
from src import config, parametrizations, reporting

REDUCED = {
    "E1_DT_EXPONENTS": (6, 7), "E1_PATHS": 4, "E1_CHUNK": 4, "E1_AGG_POINTS": 3,
    "E1_GRID_POINTS": 4, "E1_GRID_PATHS": 2, "E1_KS_PATHS": 500,
    "E2_PREFERENCES": ((0.5, 0.1),), "E2_HORIZONS": (1.0,), "E2_MC_PATHS": 2000,
    "E2_MC_STEPS": 20, "E2_CHUNK": 1000, "E2_PATHWISE_PATHS": 40, "E2_PATHWISE_CHUNK": 20,
    "E2_DT_EXPONENTS": (4, 6),
    "E3_REF_DT_EXPONENT": 10, "E3_EVAL_DT_EXPONENT": 9, "E3_MESH_EXPONENTS": (3, 5, 7),
    "E3_PATHS": 50, "E3_FINANCE_PATHS": 100, "E3_FINANCE_DT_EXPONENTS": (6, 8), "E3_CHUNK": 50,
    "E4_PATHS": 8, "E4_CHUNK": 8, "E4_DT_EXPONENTS": (6, 8), "E4_LONG_PATHS": 100,
    "E4_LONG_HORIZON": 40.0,
    "E67_DT_EXPONENTS": (5, 6), "E67_PATHS": 4, "E67_CHUNK": 4, "E67_LONG_HORIZON": 40.0,
    "E67_LONG_PATHS": 4,
    "E5_BOOTSTRAP_REPS": 100,
}


@pytest.fixture
def reduced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Reduced configuration with results written to a temporary directory."""
    for name, value in REDUCED.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(reporting, "RESULTS_DIR", tmp_path)
    return tmp_path


def read(directory: Path, name: str) -> pd.DataFrame:
    """One saved table."""
    return pd.read_csv(directory / f"{name}.csv")


def test_experiment1_identities_hold(reduced: Path) -> None:
    exp1_flow_aggregation.main()
    metrics = json.loads((reduced / "exp1_metrics.json").read_text())
    assert metrics["max_residual_on_mesh_identities"] < 1e-10
    assert (reduced / "exp1_convergence.png").exists()


def test_experiment2_alternatives_do_not_beat_candidate(reduced: Path) -> None:
    exp2_optimal_policy.main()
    metrics = json.loads((reduced / "exp2_metrics.json").read_text())
    assert metrics["alternatives_with_positive_gap"] == metrics["n_alternative_cases"]
    assert metrics["max_abs_candidate_vs_dual"] < 1e-3
    assert metrics["max_aggregate_residual"] < 1e-10


def test_experiment3_error_vanishes_with_mesh(reduced: Path) -> None:
    exp3_rolling_limit.main()
    orders = read(reduced, "exp3_orders").set_index("quantity")
    assert orders.loc["xi_abs", "error_finest"] < orders.loc["xi_abs", "error_coarsest"]
    assert orders.loc["xi_abs", "order"] > 0.7


def test_experiment4_equilibrium_conditions(reduced: Path) -> None:
    exp4_existence.main()
    table = read(reduced, "exp4_refinement")
    finest = table[table["dt"] == table["dt"].min()].set_index(["specification", "quantity"])
    for spec in exp4_existence.SPECS:
        assert finest.loc[(spec, "no_arbitrage_abs"), "max_over_paths"] < 1e-5
    assert read(reduced, "exp4_long_horizon")["bound_38_holds"].all()


@pytest.mark.parametrize("cases, prefix", [
    ((parametrizations.B_CASE, parametrizations.NO_LABOR), "exp6"),
    ((parametrizations.CHI_CASE, parametrizations.U_DECAYING), "exp7"),
])
def test_experiments6_and_7_save_their_tables(reduced: Path, cases: tuple, prefix: str) -> None:
    parametrizations.run_study(cases, prefix, "reduced run")
    table = read(reduced, f"{prefix}_refinement")
    assert set(table["case"]) == set(cases)
    assert (table.loc[table["quantity"] == "min_P", "min_over_paths"] > 0).all()
    assert (reduced / f"{prefix}_long_horizon.csv").exists()


@pytest.mark.market_data
def test_experiment5_equity_premium_exceeds_proxy(reduced: Path, macro_slice: dict) -> None:
    exp5_premium_puzzles.main()
    table = read(reduced, "exp5_table1")
    primary = table[table["primary"]]
    assert len(primary) == len(config.E5_PERIODS)
    assert (primary["ep"] > primary["hat_ep"]).all()
    assert (primary["theta"] > primary["sigma_equity"]).all()
    assert (primary["n_obs"] > 1).all()
