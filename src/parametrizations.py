"""Explicit equilibrium parametrizations of Section 5 (Examples 5.1, 5.3 and Remark 5.2).

Every case has L_t(x) = -(eta/loading) I y chi and Q_t(x) = y I u with loading = -d eta/dt
and u = chi - (eta/loading) d chi/dt; X_t = int y chi dmu and U_t = int y u dmu enter the
aggregates. The cases differ only in the primitive (B, chi or u).
"""

import resource
import time
from typing import NamedTuple

import numpy as np
from scipy.integrate import trapezoid

from data.generate_synthetic import brownian_increments, coarsen
from src import config, equilibrium
from src.numerics import convergence_order, cumulative_trapezoid
from src.population import Economy, population_series, two_factor_economy
from src.reporting import mesh_plot, save_metrics, save_table

B_CASE = "Example 5.1"
NO_LABOR = "Remark 5.2 (B=0)"
CHI_CASE = "Example 5.3 chi primitive"
U_LINEAR = "Example 5.3 u = f + offset + eps t"
U_DECAYING = "Example 5.3 u = 2 f eta/eta0"


class Fields(NamedTuple):
    """Population aggregates (time, paths or 1) and type fields (time, paths or 1, types)."""

    share: np.ndarray  # X_t
    share_rate: np.ndarray  # dX_t/dt
    chi: np.ndarray
    u: np.ndarray


def check_indices(economy: Economy) -> np.ndarray:
    """Indices of the population atoms nearest to the configured check points."""
    targets = np.array(config.E67_CHECK_POINTS)
    distance = np.linalg.norm(economy.points[None, :, :] - targets[:, None, :], axis=-1)
    return np.argmin(distance, axis=1)


def type_profile(economy: Economy, case: str) -> np.ndarray:
    """B_0(x)/int y (Example 5.1), chi_0(x) or f(x) (Example 5.3) on the atoms."""
    total_wealth = np.sum(economy.weights * economy.wealth)
    x1, x2 = economy.points[:, 0], economy.points[:, 1]
    if case == B_CASE:
        return (config.E6_B_LEVEL * (1 + np.tanh(x1)) / 2 + config.E6_B_FLOOR) / total_wealth
    if case == NO_LABOR:
        return np.zeros(x1.size)
    shape = 1 + (1 + np.tanh(x2)) / 2
    target = config.E7_CHI_MASS if case == CHI_CASE else config.E7_F_MASS
    return target * shape / np.sum(economy.weights * economy.wealth * shape)


def build_fields(economy: Economy, series: dict, times: np.ndarray, case: str) -> Fields:
    """chi, u (for the check atoms) and the aggregates X, dX/dt for one case."""
    eta, loading = series["eta"], series["loading"]
    mass = economy.weights * economy.wealth
    profile = type_profile(economy, case)
    chosen = profile[check_indices(economy)]
    aggregate = np.sum(mass * profile)
    t = times[:, None]
    if case in (B_CASE, NO_LABOR, CHI_CASE):
        decay = config.E7_CHI_DECAY if case == CHI_CASE else config.E6_B_DECAY
        g = np.exp(-decay * t)
        ratio = (eta / loading)[..., None]
        return Fields(aggregate * g, -decay * aggregate * g,
                      chosen * g[..., None], chosen * g[..., None] * (1 + decay * ratio))
    eta0 = eta[0]
    if case == U_DECAYING:
        relative = eta / eta0
        return Fields(aggregate * relative, -aggregate * loading / eta0,
                      chosen * relative[..., None], 2 * chosen * relative[..., None])
    total = mass.sum()
    offset, eps = config.E7_U_OFFSET / total, config.E7_U_SLOPE / total
    dt = times[1] - times[0]
    released = cumulative_trapezoid(loading, dt)
    weighted = cumulative_trapezoid(loading * t, dt)
    base = eta0[:, None] * chosen - (chosen + offset) * released[..., None] - eps * weighted[..., None]
    chi = base / eta[..., None]
    share = (eta0 * aggregate - (aggregate + offset * total) * released
             - eps * total * weighted) / eta
    total_u = aggregate + offset * total + eps * total * t
    u = np.broadcast_to(chosen + offset + eps * t[..., None], chi.shape)
    return Fields(share, loading / eta * (share - total_u), chi, u)


def subsistence_fields(economy: Economy, series: dict, fields: Fields) -> dict[str, np.ndarray]:
    """H_t, L_t(x) and Q_t(x) on the check atoms."""
    eta, loading = series["eta"], series["loading"]
    H = loading / series["income"]
    aggregate_income = series["income"][..., None]
    wealth = economy.wealth[check_indices(economy)]
    L = -(eta / loading)[..., None] * aggregate_income * wealth * fields.chi
    Q = wealth * aggregate_income * fields.u
    return {"H": H, "L": L, "Q": Q}


def type_diagnostics(economy: Economy, series: dict, fields: Fields, dt: float,
                     case: str) -> dict[str, np.ndarray]:
    """Per-path bounds, signs and pathwise constancy of H L - int H Q on the check atoms."""
    values = subsistence_fields(economy, series, fields)
    H = values["H"][..., None]
    HL, HQ = H * values["L"], H * values["Q"]
    index = check_indices(economy)
    bound = economy.wealth[index] * series["eta"][0, 0] * fields.chi[0, 0]
    integral = cumulative_trapezoid(HQ, dt)
    scale = np.where(bound > 0, bound, 1.0)
    checks = {
        "min_Q": values["Q"].min(axis=(0, 2)),
        "max_L": values["L"].max(axis=(0, 2)),
        "max_abs_HL_over_bound": (np.abs(HL) / scale).max(axis=(0, 2)),
        "constancy_HL_minus_int_HQ_rel": (np.abs(HL - integral - HL[0]) / scale).max(axis=(0, 2)),
        "constant_value_error_rel": (np.abs(HL[0] + bound) / scale).max(axis=-1),
    }
    if case in (U_LINEAR, U_DECAYING):
        checks.update(u_primitive_diagnostics(series, fields, dt))
    return checks


def u_primitive_diagnostics(series: dict, fields: Fields, dt: float) -> dict[str, np.ndarray]:
    """Inequalities (51), chi >= 0, d chi/dt <= 0 and u = chi + (eta/d eta) d chi/dt."""
    eta, loading = series["eta"][..., None], series["loading"][..., None]
    chi, u = fields.chi, fields.u
    f = chi[0]
    released = cumulative_trapezoid(loading * u, dt)
    left = eta * u + released
    by_parts = eta[0] * u[0] + cumulative_trapezoid_increments(eta, u)
    slope = np.diff(chi, axis=0) / dt
    ratio = eta / loading
    mid = lambda a: 0.5 * (a[1:] + a[:-1])
    identity = mid(chi) - mid(ratio) * slope - mid(u)
    return {
        "min_chi": chi.min(axis=(0, 2)),
        "max_dchi_dt": slope.max(axis=(0, 2)),
        "min_slack_51_left": (left - eta[0] * f).min(axis=(0, 2)),
        "min_slack_51_right": (eta[0] * f - released).min(axis=(0, 2)),
        "integration_by_parts_residual": np.abs(left - by_parts).max(axis=(0, 2)),
        "u_identity_residual": np.abs(identity).max(axis=(0, 2)) / np.abs(u).max(),
    }


def cumulative_trapezoid_increments(eta: np.ndarray, u: np.ndarray) -> np.ndarray:
    """int_0^t eta du on the grid with midpoint eta (Stieltjes sum)."""
    steps = 0.5 * (eta[1:] + eta[:-1]) * np.diff(u, axis=0)
    return np.concatenate([np.zeros((1,) + steps.shape[1:]), np.cumsum(steps, axis=0)])


def non_degeneracy(series: dict) -> dict[str, np.ndarray]:
    """Condition (49) for n = 2: u orthogonal to Sigma^gamma, v orthogonal to Sigma^I.

    With unit u, v signed so that u.Sigma^I, v.Sigma^gamma >= 0 the sum is positive iff
    Sigma^I and Sigma^gamma are linearly independent.
    """
    a, b = series["diff_loading"], series["diff_income"]
    cross = np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])
    norm_a, norm_b = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return {
        "min_sin_angle_Sigma": (cross / (norm_a * norm_b)).min(axis=0),
        "min_uSigmaI_plus_vSigmaGamma": (cross / norm_a + cross / norm_b).min(axis=0),
    }


def path_checks(economy: Economy, series: dict, dw: np.ndarray, dt: float,
                case: str) -> dict[str, np.ndarray]:
    """All per-path diagnostics of one parametrization."""
    times = np.arange(dw.shape[0] + 1) * dt
    fields = build_fields(economy, series, times, case)
    eq = equilibrium.coefficients(series, fields.share, fields.share_rate)
    window = int(round(config.E67_WINDOW / dt))
    total_u = fields.share - series["eta"] * fields.share_rate / series["loading"]
    price_formula = series["eta"] * series["income"] * (1 - fields.share) / series["loading"]
    kappa = (np.sum(eq["theta"] * eq["sigma"], axis=-1) / np.sum(eq["sigma"] ** 2, axis=-1))
    checks = {
        "min_P": eq["P"].min(axis=0),
        "price_identity_L_plus_eta_over_H": np.abs(
            (eq["L"] + series["eta"] / eq["H"]) / price_formula - 1).max(axis=0),
        "max_int_y_chi": np.broadcast_to(fields.share, eq["P"].shape).max(axis=0),
        "max_int_y_u": np.broadcast_to(total_u, eq["P"].shape).max(axis=0),
        "min_u": fields.u.min(axis=(0, 2)),
        "H0_error": np.abs(eq["H"][0] - 1),
        "no_arbitrage_abs": np.abs(eq["no_arbitrage"]).max(axis=0),
        "kappa_minus_one_abs": np.abs(kappa - 1).max(axis=0),
        "log_H_reconstruction": equilibrium.reconstruction_error(
            eq["H"], -eq["r"], -eq["theta"], dw, dt),
        "log_P_reconstruction": equilibrium.reconstruction_error(
            eq["P"], eq["b"], eq["sigma"], dw, dt),
    }
    checks.update(equilibrium.volatility_checks(series, eq, dw, window, dt))
    checks.update(equilibrium.clearing_residuals(series, eq, dw, window, dt))
    checks.update(type_diagnostics(economy, series, fields, dt, case))
    checks.update(non_degeneracy(series))
    return checks


def refinement_study(economy: Economy, cases: tuple[str, ...]) -> list[dict]:
    """Diagnostics of every case on common Brownian paths for every mesh."""
    finest = max(config.E67_DT_EXPONENTS)
    steps = int(round(config.HORIZON_2D * 2**finest))
    stats: dict[tuple, list] = {}
    for start in range(0, config.E67_PATHS, config.E67_CHUNK):
        size = min(config.E67_CHUNK, config.E67_PATHS - start)
        fine = brownian_increments((config.SEED, 67, start), size, steps, 2, 2.0**-finest)
        for k in config.E67_DT_EXPONENTS:
            dw, dt = coarsen(fine, 2 ** (finest - k)), 2.0**-k
            series = population_series(economy, dw, dt)
            for case in cases:
                for name, values in path_checks(economy, series, dw, dt, case).items():
                    stats.setdefault((case, k, name), []).append(values)
        print(f"chunk {start} done", flush=True)
    rows = []
    for (case, k, name), parts in stats.items():
        values = np.concatenate(parts)
        rows.append({"case": case, "quantity": name, "dt": 2.0**-k, "n_paths": values.size,
                     "mean_over_paths": values.mean(), "se": values.std() / np.sqrt(values.size),
                     "min_over_paths": values.min(), "max_over_paths": values.max()})
    return rows


def long_horizon_study(economy: Economy, cases: tuple[str, ...]) -> list[dict]:
    """int_0^inf H Q(x) dt against y eta_0 chi_0, and the sign of chi over long horizons."""
    dt = config.E67_LONG_DT
    steps = int(round(config.E67_LONG_HORIZON / dt))
    times = np.arange(steps + 1) * dt
    stats: dict[tuple, list] = {}
    for start in range(0, config.E67_LONG_PATHS, config.E67_CHUNK):
        size = min(config.E67_CHUNK, config.E67_LONG_PATHS - start)
        dw = brownian_increments((config.SEED, 68, start), size, steps, 2, dt)
        series = population_series(economy, dw, dt, with_ito=False)
        for case in cases:
            fields = build_fields(economy, series, times, case)
            values = subsistence_fields(economy, series, fields)
            total = trapezoid(values["H"][..., None] * values["Q"], dx=dt, axis=0)
            index = check_indices(economy)
            target = economy.wealth[index] * series["eta"][0, 0] * fields.chi[0, 0]
            scale = np.where(target > 0, target, 1.0)
            negative = np.broadcast_to(fields.chi.min(axis=-1) < 0, series["eta"].shape)
            for name, value in {
                "int_HQ_over_target_minus_1": (total - target) / scale,
                "chi_negative": negative.any(axis=0).astype(float),
                "first_negative_chi_time": np.where(
                    negative.any(axis=0), times[np.argmax(negative, axis=0)], np.nan),
                "eta_T_over_eta_0": series["eta"][-1] / series["eta"][0],
            }.items():
                stats.setdefault((case, name), []).append(np.ravel(value))
    rows = []
    for (case, name), parts in stats.items():
        values = np.concatenate(parts)
        finite = values[np.isfinite(values)]
        rows.append({
            "case": case, "quantity": name, "horizon": config.E67_LONG_HORIZON,
            "mean": finite.mean() if finite.size else np.nan,
            "min": finite.min() if finite.size else np.nan,
            "max": finite.max() if finite.size else np.nan, "n": finite.size})
    return rows


def run_study(cases: tuple[str, ...], prefix: str, title: str) -> None:
    """Mesh refinement and long-horizon studies of the given cases, saved to results/."""
    started = time.time()
    economy = two_factor_economy()
    # int B_0 y dmu < int y dmu, i.e. int y chi_0 dmu < 1 with chi_0 = B_0 / int y dmu.
    assert np.sum(economy.weights * economy.wealth * type_profile(economy, B_CASE)) < 1.0
    table = save_table(refinement_study(economy, cases), f"{prefix}_refinement")
    long_table = save_table(long_horizon_study(economy, cases), f"{prefix}_long_horizon")

    plotted = table[table["quantity"].isin(
        ["constancy_HL_minus_int_HQ_rel", "log_P_reconstruction", "log_H_reconstruction",
         "sigma_rmse", "theta_rmse", "stock", "u_identity_residual"])]
    plotted = plotted.assign(series=plotted["case"] + ": " + plotted["quantity"])
    mesh_plot(plotted[plotted["mean_over_paths"] > 1e-13], "dt", "mean_over_paths", "series",
              title, f"{prefix}_convergence")
    orders = []
    for (case, name), part in table.groupby(["case", "quantity"], sort=False):
        if (part["mean_over_paths"] > 1e-10).all() and name in set(plotted["quantity"]):
            orders.append({"case": case, "quantity": name, "order": convergence_order(
                part["dt"].to_numpy(), part["mean_over_paths"].to_numpy())})
    save_table(orders, f"{prefix}_orders")
    save_metrics({
        "n_paths": config.E67_PATHS,
        "finest_dt": 2.0**-max(config.E67_DT_EXPONENTS),
        "runtime_seconds": round(time.time() - started, 1),
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }, f"{prefix}_metrics")
    print(long_table.to_string())
