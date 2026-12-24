"""Experiment 4: construction and verification of a short-horizon Duesenberry equilibrium.

Theorem 4.6 and Definition 4.4: state price H = -d eta/I (Eq. 30), market price (Eq. 31),
clearing of the three markets, b + delta - r = sigma theta, the Smooth Market Condition
(35) and the bounds (34), (38). Run: python -m exp.exp4_existence
"""

import resource
import time

import numpy as np
import statsmodels.api as sm
from numpy.polynomial import hermite_e
from scipy.integrate import trapezoid

from data.generate_synthetic import brownian_increments, coarsen
from src import conditional, config, equilibrium
from src.numerics import convergence_order, cumulative_sum
from src.population import Economy, one_factor_economy, population_series
from src.reporting import mesh_plot, save_metrics, save_table

SPECS = ("constant share", "state-dependent share")


def brownian_state(economy: Economy, x: np.ndarray, t: float) -> np.ndarray:
    """Brownian state W_t recovered from the explicit flow of the first type."""
    shift = x[:, 0, 0] - economy.points[0, 0] - config.E4_FLOW_DRIFT * t
    return shift / config.E4_FLOW_VOL


def constant_share_case(economy: Economy, dw: np.ndarray, dt: float) -> tuple[dict, dict]:
    """Population series and equilibrium for Q = lambda I, where L = -lambda eta / H."""
    series = population_series(economy, dw, dt)
    share = np.full((dw.shape[0] + 1, 1), config.E4_ENDOWMENT_SHARE)
    return series, equilibrium.coefficients(series, share, np.zeros_like(share))


def state_share_case(economy: Economy, solution: conditional.Solution, tables: tuple,
                     dw: np.ndarray, dt: float) -> tuple[dict, dict]:
    """Equilibrium for Q = lambda(phi) I with N = -H L from the Feynman-Kac solution.

    H P = eta - N; its Ito coefficients give sigma = theta + diffusion(HP)/(HP) and
    b = drift(HP)/(HP) + r + theta^2 + theta diffusion(HP)/(HP).
    """
    d_t, d_w, d_ww = tables
    mass = economy.weights

    def observe(k: int, x: np.ndarray, z: np.ndarray) -> dict:
        t = k * dt
        w = brownian_state(economy, x, t)
        value = conditional.interpolate(solution, solution.values, t, w)
        slope = conditional.interpolate(solution, d_w, t, w)
        generator = (conditional.interpolate(solution, d_t, t, w)
                     + 0.5 * conditional.interpolate(solution, d_ww, t, w))
        gamma = economy.impatience.value(x)
        income = economy.income.value(x) * mass
        ratio = np.sum(income * conditional.endowment_share(x[..., 0]), axis=1) / income.sum(axis=1)
        return {
            "annuity": np.sum(mass * z * value, axis=1),
            "annuity_diffusion": np.sum(mass * z * slope, axis=1),
            "annuity_drift": np.sum(mass * z * (generator - gamma * value), axis=1),
            "ratio": ratio,
        }

    series = population_series(economy, dw, dt, observe)
    base = equilibrium.coefficients(series, np.zeros((1, 1)), np.zeros((1, 1)))
    eta, loading, income = series["eta"], series["loading"], series["income"]
    H, theta, r = base["H"], base["theta"], base["r"]
    ratio, annuity = series["ratio"], series["annuity"]
    value = eta - annuity
    drift = -loading - series["annuity_drift"]
    diffusion = -series["annuity_diffusion"][..., None]
    relative = diffusion / value[..., None]
    price = value / H
    delta = income * (1.0 - ratio) / price
    b = drift / value + r + np.sum(theta * (theta + relative), axis=-1)
    sigma = theta + relative
    return series, {
        "H": H, "P": price, "L": -annuity / H, "Q": income * ratio, "r": r, "theta": theta,
        "b": b, "sigma": sigma, "delta": delta,
        "no_arbitrage": b + delta - r - np.sum(sigma * theta, axis=-1),
    }


def path_checks(series: dict, eq: dict, dw: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """Per-path diagnostics of the equilibrium properties."""
    window = int(round(config.E4_WINDOW / dt))
    H, price, sigma, theta = eq["H"], eq["P"], eq["sigma"], eq["theta"]
    kappa = np.sum(theta * sigma, axis=-1) / np.sum(sigma**2, axis=-1)
    exact = equilibrium.window_average(sigma, window)
    realized = equilibrium.realized_volatility(price, dw, window, dt)
    theta_realized = -equilibrium.realized_volatility(H, dw, window, dt)
    theta_exact = equilibrium.window_average(theta, window)
    sigma_scale = np.sqrt(np.mean(np.sum(exact**2, axis=-1)))
    theta_scale = np.sqrt(np.mean(np.sum(theta_exact**2, axis=-1)))
    rate_gap = equilibrium.realized_drift(H, window, dt) + equilibrium.window_average(
        eq["r"], window)
    drift_gap = equilibrium.realized_drift(price, window, dt) - equilibrium.window_average(
        eq["b"], window)
    checks = {
        "H0_error": np.abs(H[0] - 1.0),
        "min_H": H.min(axis=0),
        "min_P": price.min(axis=0),
        "max_eta_increment": np.diff(series["eta"], axis=0).max(axis=0),
        "no_arbitrage_abs": np.abs(eq["no_arbitrage"]).max(axis=0),
        "log_H_reconstruction": equilibrium.reconstruction_error(H, -eq["r"], -theta, dw, dt),
        "log_P_reconstruction": equilibrium.reconstruction_error(price, eq["b"], sigma, dw, dt),
        "sigma_realized_rmse": np.sqrt(np.mean(
            np.sum((realized - exact)**2, axis=-1), axis=0)) / sigma_scale,
        "theta_realized_rmse": np.sqrt(np.mean(
            np.sum((theta_realized - theta_exact)**2, axis=-1), axis=0)) / theta_scale,
        "r_realized_minus_exact": rate_gap.mean(axis=0),
        "b_realized_minus_exact": drift_gap.mean(axis=0),
        "min_abs_sigma": np.linalg.norm(sigma, axis=-1).min(axis=0),
        "kappa_min": kappa.min(axis=0),
        "kappa_max": kappa.max(axis=0),
        "kappa_max_step": np.abs(np.diff(kappa, axis=0)).max(axis=0),
        "r_mean": eq["r"].mean(axis=0),
        "theta_mean": theta[..., 0].mean(axis=0),
        "b_mean": eq["b"].mean(axis=0),
        "sigma_mean": sigma[..., 0].mean(axis=0),
        "delta_mean": eq["delta"].mean(axis=0),
    }
    # Martingale representation of M = H L - int H Q (Eq. 21) with the exact diffusion.
    annuity_diffusion = series.get("annuity_diffusion")
    martingale_diffusion = (np.zeros_like(sigma) if annuity_diffusion is None
                            else -annuity_diffusion[..., None])
    martingale = H * eq["L"] - equilibrium.discounted_endowment(H, eq["Q"], dt)
    stochastic = cumulative_sum(np.sum(martingale_diffusion[:-1] * dw, axis=-1))
    checks["martingale_representation"] = np.abs(
        martingale - martingale[0] - stochastic).max(axis=0) / (H * price).mean()
    checks.update(equilibrium.clearing_residuals(
        series, eq, dw, window, dt, martingale_diffusion))
    return checks


def refinement_study(economy: Economy) -> list[dict]:
    """Diagnostics of both endowment specifications on the same paths for every mesh."""
    solution = conditional.solve_endowment_pde(economy, config.E4_HORIZON)
    tables = conditional.derivatives(solution)
    finest = max(config.E4_DT_EXPONENTS)
    steps = int(round(config.E4_HORIZON * 2**finest))
    stats: dict[tuple, dict[str, list]] = {}
    for start in range(0, config.E4_PATHS, config.E4_CHUNK):
        size = min(config.E4_CHUNK, config.E4_PATHS - start)
        fine = brownian_increments((config.SEED, 40, start), size, steps, 1, 2.0**-finest)
        for k in config.E4_DT_EXPONENTS:
            dw, dt = coarsen(fine, 2 ** (finest - k)), 2.0**-k
            for spec in SPECS:
                if spec == SPECS[0]:
                    series, eq = constant_share_case(economy, dw, dt)
                else:
                    series, eq = state_share_case(economy, solution, tables, dw, dt)
                entry = stats.setdefault((spec, k), {})
                for name, values in path_checks(series, eq, dw, dt).items():
                    entry.setdefault(name, []).append(values)
        print(f"chunk {start} done", flush=True)
    rows = []
    for (spec, k), entry in stats.items():
        for name, parts in entry.items():
            values = np.concatenate(parts)
            rows.append({
                "specification": spec, "quantity": name, "dt": 2.0**-k, "n_paths": values.size,
                "mean_over_paths": values.mean(), "se": values.std() / np.sqrt(values.size),
                "min_over_paths": values.min(), "max_over_paths": values.max()})
    return rows


def long_horizon_study(economy: Economy) -> tuple[list[dict], list[dict]]:
    """eta -> 0, Eqs. (34) and (38), and checks of the PDE solution by Monte Carlo.

    The Monte Carlo of int H Q^mu = int (-d eta) Q^mu/I^mu checks G_i(0, 0), and a
    least-squares regression on W_t checks G_i(t, .).
    """
    dt, horizon = config.E4_LONG_DT, config.E4_LONG_HORIZON
    steps, first = int(round(horizon / dt)), int(round(config.E4_REGRESSION_TIME / dt))
    solution = conditional.solve_endowment_pde(economy, config.E4_REGRESSION_TIME)
    mass = economy.weights
    totals: dict[str, list] = {}
    states, targets = [], []
    for start in range(0, config.E4_LONG_PATHS, config.E4_CHUNK):
        size = min(config.E4_CHUNK, config.E4_LONG_PATHS - start)
        dw = brownian_increments((config.SEED, 41, start), size, steps, 1, dt)

        def observe(k: int, x: np.ndarray, z: np.ndarray) -> dict:
            income = economy.income.value(x) * mass
            share = conditional.endowment_share(x[..., 0])
            ratio = np.sum(income * share, axis=1) / income.sum(axis=1)
            flow = economy.impatience.value(x) * z * ratio[:, None]
            return {"ratio": ratio, "flow": flow, "z": z}

        series = population_series(economy, dw, dt, observe, with_ito=False)
        eta, loading = series["eta"], series["loading"]
        for name, integrand in (
                (SPECS[0], config.E4_ENDOWMENT_SHARE * loading),
                (SPECS[1], loading * series["ratio"]),
                ("loading", loading)):
            totals.setdefault(name, []).append(trapezoid(integrand, dx=dt, axis=0))
        totals.setdefault("eta_T_over_eta_0", []).append(eta[-1] / eta[0])
        states.append(dw[:first, :, 0].sum(axis=0))
        targets.append(trapezoid(series["flow"][first:], dx=dt, axis=0) / series["z"][first])
    eta0 = float(np.sum(mass * economy.wealth))
    rows = []
    for name in SPECS:
        values = np.concatenate(totals[name])
        rows.append({
            "specification": name, "integral_HQ_mean": values.mean(),
            "se": values.std() / np.sqrt(values.size), "integral_HQ_max": values.max(),
            "eta_0": eta0, "bound_38_holds": bool(values.max() <= eta0)})
    pde_value = float(np.sum(mass * economy.wealth * solution.values[0, solution.w.size // 2]))
    rows[1]["pde_value"] = pde_value
    rows[0]["pde_value"] = config.E4_ENDOWMENT_SHARE * eta0
    for row in rows:
        row["mc_over_pde_minus_1"] = row["integral_HQ_mean"] / row["pde_value"] - 1.0
        # With a constant share the integral is deterministic up to quadrature error.
        row["mc_minus_pde_in_se"] = ((row["integral_HQ_mean"] - row["pde_value"]) / row["se"]
                                     if row["se"] > 1e-5 else np.nan)
        row["eta_T_over_eta_0_max"] = np.concatenate(totals["eta_T_over_eta_0"]).max()
    return rows, regression_check(solution, np.concatenate(states),
                                  np.concatenate(targets), economy)


def regression_check(solution: conditional.Solution, state: np.ndarray, target: np.ndarray,
                     economy: Economy) -> list[dict]:
    """Longstaff-Schwartz style regression of the discounted integrals on He_n(W_t/sqrt t)."""
    t = config.E4_REGRESSION_TIME
    basis = lambda w: hermite_e.hermevander(w / np.sqrt(t), config.E4_REGRESSION_DEGREE)
    nodes = np.array([-1.0, 0.0, 1.0]) * np.sqrt(t)
    exact = conditional.interpolate(solution, solution.values, t, nodes)
    fitted = np.stack([sm.OLS(target[:, i], basis(state)).fit().predict(basis(nodes))
                       for i in range(target.shape[1])], axis=1)
    return [{"t": t, "w": w, "max_abs_gap_over_types": np.abs(fitted[j] - exact[j]).max(),
             "mean_G_pde": exact[j] @ economy.weights / economy.weights.sum(),
             "mean_G_regression": fitted[j] @ economy.weights / economy.weights.sum()}
            for j, w in enumerate(nodes)]


def main() -> None:
    """Run the mesh refinement and long-horizon studies and save the results."""
    started = time.time()
    economy = one_factor_economy()
    table = save_table(refinement_study(economy), "exp4_refinement")
    print(f"refinement done {time.time() - started:.0f}s", flush=True)
    long_rows, regression_rows = long_horizon_study(economy)
    long_table = save_table(long_rows, "exp4_long_horizon")
    regression = save_table(regression_rows, "exp4_regression")

    plotted = table[table["quantity"].isin(
        ["log_H_reconstruction", "log_P_reconstruction", "stock", "sigma_realized_rmse",
         "theta_realized_rmse", "no_arbitrage_abs", "martingale_representation"])]
    plotted = plotted.assign(series=plotted["specification"] + ": " + plotted["quantity"])
    mesh_plot(plotted, "dt", "mean_over_paths", "series",
              "Experiment 4: equilibrium residuals vs Euler mesh", "exp4_convergence")
    finest = table[table["dt"] == table["dt"].min()]
    compatibility_lhs = np.sum(economy.weights * economy.wealth
                                  * economy.impatience.value(economy.points))
    metrics = {"compatibility_residual_Eq33": compatibility_lhs - np.sum(
        economy.weights * economy.income.value(economy.points))}
    for spec, part in finest.groupby("specification", sort=False):
        key = spec.split()[0]
        values = part.set_index("quantity")
        for name in ("H0_error", "no_arbitrage_abs", "commodity", "money", "stock_exact"):
            metrics[f"{key}_{name}_max"] = values.loc[name, "max_over_paths"]
        for name in ("stock", "martingale_representation", "log_H_reconstruction",
                     "log_P_reconstruction"):
            metrics[f"{key}_{name}_mean"] = values.loc[name, "mean_over_paths"]
        for name in ("min_H", "min_P", "min_abs_sigma"):
            metrics[f"{key}_{name}"] = values.loc[name, "min_over_paths"]
        metrics[f"{key}_max_eta_increment"] = values.loc["max_eta_increment", "max_over_paths"]
    for (spec, name), part in table.groupby(["specification", "quantity"], sort=False):
        if name in ("stock", "martingale_representation", "log_H_reconstruction",
                    "log_P_reconstruction"):
            metrics[f"{spec.split()[0]}_{name}_order"] = convergence_order(
                part["dt"].to_numpy(), part["mean_over_paths"].to_numpy())
    metrics["runtime_seconds"] = round(time.time() - started, 1)
    metrics["peak_memory_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    save_metrics(metrics, "exp4_metrics")
    print(long_table.to_string())
    print(regression.to_string())
    print(metrics)


if __name__ == "__main__":
    main()
