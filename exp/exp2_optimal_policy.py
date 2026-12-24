"""Experiment 2: optimal consumption and investment (Theorem 3.8, Corollary 3.9).

Verifies the financing identity (13), the deflated identity (15), the budget identity
and inequality (23), the optimality inequality (18) against feasible alternatives and
the aggregate identities of Corollary 3.9. Run: python -m exp.exp2_optimal_policy
"""

import resource
import time
from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import brownian_increments
from src import config, policy
from src.market import (ENDOWMENT_KINDS, deflated_residual, endowment, financing_residual,
                        smooth_market_kappa, state_price)
from src.numerics import convergence_order, cumulative_sum, cumulative_trapezoid
from src.reporting import save_figure, save_metrics, save_table

Y = np.asarray(config.TYPE_WEALTH)
Q_LEVEL = np.asarray(config.TYPE_ENDOWMENT)
MASS = np.asarray(config.TYPE_WEIGHTS)


def increments(dt: float) -> np.ndarray:
    """Brownian increments of all pathwise paths, aggregated from the finest grid."""
    fine_dt = 2.0 ** -max(config.E2_DT_EXPONENTS)
    fine = brownian_increments(
        (config.SEED, 20), config.E2_PATHWISE_PATHS,
        int(round(config.E2_PATHWISE_HORIZON / fine_dt)), 1, fine_dt)
    stride = int(round(dt / fine_dt))
    return fine.reshape(-1, stride, *fine.shape[1:]).sum(axis=1)


def path_chunks(dt: float) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (t, dW, H) for consecutive path chunks; the last axis broadcasts over types."""
    dw_all = increments(dt)
    t = (np.arange(dw_all.shape[0] + 1) * dt)[:, None, None]
    for start in range(0, config.E2_PATHWISE_PATHS, config.E2_PATHWISE_CHUNK):
        dw = dw_all[:, start : start + config.E2_PATHWISE_CHUNK]
        yield t, dw, state_price(t, cumulative_sum(dw))


def identity_study() -> list[dict]:
    """Pathwise residuals of identities (13), (15), (22) for both endowment structures."""
    kappa = smooth_market_kappa()
    rows = []
    for exponent in config.E2_DT_EXPONENTS:
        dt = 2.0**-exponent
        residuals: dict[tuple, list[np.ndarray]] = {}
        for t, dw, H in path_chunks(dt):
            for kind in ENDOWMENT_KINDS:
                Q, L, varpi = endowment(kind, t, H, Q_LEVEL)
                income_residual = financing_residual(t, dw, L, 0.0 * Q, Q, -varpi)
                for alpha, beta in config.E2_PREFERENCES:
                    gamma = policy.impatience(alpha, beta)
                    xi, c, pi = policy.consumption_policy(
                        H, L, varpi, Y, gamma * t, gamma, kappa)
                    account = xi - L
                    budget = H * account + cumulative_trapezoid(H * c, dt) - Y
                    financing = financing_residual(t, dw, xi, c, Q, pi)
                    deflated = deflated_residual(t, dw, H, xi, c, Q, pi)
                    values = {
                        "financing identity (13)": np.abs(financing).max(axis=0),
                        "income claim identity": np.abs(income_residual).max(axis=0),
                        "deflated identity (15)": np.abs(deflated).max(axis=0),
                        "budget identity (22)": np.abs(budget).max(axis=0),
                        "martingale integrand H(pi_C sigma - xi_C theta)": np.abs(
                            H * ((pi + varpi) * config.STOCK_VOL - account * config.THETA)
                        ).max(axis=0),
                    }
                    for name, value in values.items():
                        residuals.setdefault((kind, alpha, beta, name), []).append(value)
        for (kind, alpha, beta, name), parts in residuals.items():
            value = np.concatenate(parts)
            rows.append({"endowment": kind, "alpha": alpha, "beta": beta, "dt": dt,
                         "quantity": name, "mean_over_paths": value.mean(),
                         "max_over_paths": value.max()})
    return rows


def tameness_and_aggregates() -> tuple[list[dict], list[dict]]:
    """Admissibility, state-tameness and the Corollary 3.9 aggregates on the finest grid."""
    dt = 2.0 ** -max(config.E2_DT_EXPONENTS)
    kappa = smooth_market_kappa()
    minima: dict[tuple, list[tuple]] = {}
    residuals: dict[tuple, np.ndarray] = {}
    for t, _, H in path_chunks(dt):
        for kind in ENDOWMENT_KINDS:
            Q, L, varpi = endowment(kind, t, H, Q_LEVEL)
            for alpha, beta in config.E2_PREFERENCES:
                key = (kind, alpha, beta)
                gamma = policy.impatience(alpha, beta)
                xi, c, pi = policy.consumption_policy(H, L, varpi, Y, gamma * t, gamma, kappa)
                minima.setdefault(key, []).append(
                    ((xi - L).min(), (H * xi).min(), (H * L).min(axis=(0, 2))))
                eta = np.exp(-gamma * t[..., 0]) * np.sum(MASS * Y)
                Hm, mass_L = H[..., 0], L @ MASS
                d_eta = np.gradient(eta, dt, axis=0, edge_order=2)
                worst = np.array([
                    np.abs((xi @ MASS - mass_L) * Hm / eta - 1).max(),
                    np.abs((c @ MASS) * Hm / (gamma * eta) - 1).max(),
                    np.abs((c @ MASS) * Hm / (-d_eta) - 1).max(),
                    np.abs(pi @ MASS - (eta * kappa / Hm - varpi @ MASS)).max(),
                ])
                residuals[key] = np.maximum(residuals.get(key, 0.0), worst)
    tameness, aggregates = [], []
    for (kind, alpha, beta), parts in minima.items():
        account_min, wealth_min, claim_min = zip(*parts)
        running_min = np.concatenate(claim_min)
        tameness.append({
            "endowment": kind, "alpha": alpha, "beta": beta,
            "min_xi_minus_L": min(account_min),
            "min_H_xi": min(wealth_min),
            "min_H_L_first_10pct_paths": running_min[: running_min.size // 10].min(),
            "min_H_L_all_paths": running_min.min(),
            "H_L_uniform_lower_bound": (
                -Q_LEVEL.max() / config.ENDOWMENT_DECAY if kind == "state_price"
                else -np.inf),
        })
    for (kind, alpha, beta), worst in residuals.items():
        aggregates.append({
            "endowment": kind, "alpha": alpha, "beta": beta,
            "xi_minus_L_vs_eta_over_H": worst[0],
            "c_vs_gamma_eta_over_H": worst[1],
            "c_vs_numerical_minus_deta_over_H": worst[2],
            "pi_vs_eta_kappa_over_H_minus_varpi": worst[3],
        })
    return tameness, aggregates


def strategies(t: np.ndarray, w: np.ndarray, horizon: float, gamma: float):
    """Yield (name, stock multiple, consumption multiple, H c, H xi^C) per unit y."""
    decay = np.exp(-gamma * t)
    yield "candidate (Theorem 3.8)", 1.0, 1.0, gamma * decay, decay
    for m, lam in config.E2_PROPORTIONAL:
        Hc, Hw = policy.proportional_account(t[:, None], w, m, lam, gamma)
        yield f"proportional m={m:g} lambda={lam:g}", m, lam, Hc, Hw
    for lam in config.E2_CONSUMPTION_SCALES:
        factor = lambda u, lam=lam: np.full_like(u, lam)
        Hc, Hw = policy.bond_adjusted_account(t, w, factor, gamma)
        yield f"bond-adjusted c~={lam:g}c", None, None, Hc, Hw
    for tilt in config.E2_CONSUMPTION_TILTS:
        factor = lambda u, k=tilt: 1.0 + k * (u / horizon - 0.5)
        Hc, Hw = policy.bond_adjusted_account(t, w, factor, gamma)
        yield f"tilted c~=c(1{tilt:+g}(t/T-1/2))", None, None, Hc, Hw


def optimality_study() -> list[dict]:
    """Monte Carlo expected utility and budget of all strategies (per unit y)."""
    rows = []
    for horizon in config.E2_HORIZONS:
        t = np.linspace(0.0, horizon, config.E2_MC_STEPS + 1)
        dt = horizon / config.E2_MC_STEPS
        sums: dict[tuple, np.ndarray] = {}
        for start in range(0, config.E2_MC_PATHS, config.E2_CHUNK):
            size = min(config.E2_CHUNK, config.E2_MC_PATHS - start)
            dw = brownian_increments((config.SEED, 21, start), size, config.E2_MC_STEPS, 1, dt)
            w = cumulative_sum(dw[..., 0])
            for alpha, beta in config.E2_PREFERENCES:
                gamma = policy.impatience(alpha, beta)
                best = policy.path_utility_and_budget(
                    t, gamma * np.exp(-gamma * t), np.exp(-gamma * t), alpha, beta)[0]
                for name, m, lam, Hc, Hw in strategies(t, w, horizon, gamma):
                    utility, budget = policy.path_utility_and_budget(t, Hc, Hw, alpha, beta)
                    budget = budget - policy.budget_quadrature_bias(t, gamma * (lam or 1.0))
                    utility = np.broadcast_to(utility, (size,))
                    budget = np.broadcast_to(budget, (size,))
                    gap = best - utility
                    moments = np.array([
                        utility.sum(), (utility**2).sum(), budget.sum(), (budget**2).sum(),
                        gap.sum(), (gap**2).sum(), float(size)])
                    key = (alpha, beta, name, m, lam)
                    sums[key] = sums.get(key, 0.0) + moments
        for (alpha, beta, name, m, lam), s in sums.items():
            n = s[6]
            mean = lambda i: s[i] / n
            stderr = lambda i: np.sqrt(max(s[i + 1] / n - (s[i] / n) ** 2, 0.0) / n)
            best = policy.value_function(1.0, alpha, beta)
            rows.append({
                "alpha": alpha, "beta": beta, "gamma0": policy.impatience(alpha, beta),
                "T": horizon, "strategy": name, "expected_utility": mean(0),
                "utility_se": stderr(0), "budget": mean(2), "budget_se": stderr(2),
                "closed_form_utility": (
                    policy.proportional_value(horizon, m, lam, alpha, beta)
                    if m is not None else np.nan),
                "relative_gap": mean(4) / best, "gap_se": stderr(4) / best,
            })
    return rows


def dual_checks() -> list[dict]:
    """Candidate value against the dual bound and the closed forms of I1, I2."""
    rows = []
    for alpha, beta in config.E2_PREFERENCES:
        gamma = policy.impatience(alpha, beta)
        inverse_error = 0.0
        for t in (0.0, 0.5, 2.0):
            for z in (0.1, 1.0, 3.0):
                closed = (policy.inverse_marginal1(t, z, alpha, beta),
                          policy.inverse_marginal2(t, z, alpha, beta))
                for final, value in enumerate(closed):
                    numeric = policy.inverse_marginal_numeric(t, z, alpha, beta, bool(final))
                    inverse_error = max(inverse_error, abs(numeric / value - 1.0))
        residual = policy.symbolic_time_consistency(alpha, beta)
        for horizon in config.E2_HORIZONS:
            for y in config.TYPE_WEALTH:
                t = np.linspace(0.0, horizon, config.E2_MC_STEPS * 20 + 1)
                candidate = policy.path_utility_and_budget(
                    t, gamma * y * np.exp(-gamma * t), y * np.exp(-gamma * t), alpha, beta)[0]
                dual = policy.dual_value(y, horizon, alpha, beta)
                rows.append({
                    "alpha": alpha, "beta": beta, "T": horizon, "y": y,
                    "candidate_utility": float(candidate), "dual_value": dual,
                    "closed_form_value": policy.value_function(y, alpha, beta),
                    "relative_difference": float(candidate) / dual - 1.0,
                    "inverse_marginal_max_rel_error": inverse_error,
                    "time_consistency_symbolic_residual": float(residual),
                })
    return rows


def plot_gaps(table: pd.DataFrame) -> None:
    """Relative utility gap of each alternative strategy against the horizon."""
    alpha, beta = config.E2_PREFERENCES[len(config.E2_PREFERENCES) // 2]
    part = table[(table["alpha"] == alpha) & (table["beta"] == beta)
                 & (table["strategy"] != "candidate (Theorem 3.8)")]
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, group in part.groupby("strategy", sort=False):
        ax.plot(group["T"], group["relative_gap"], marker="o", label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("horizon T (years)")
    ax.set_ylabel("(U candidate - U alternative) / U candidate")
    ax.set_title(f"Experiment 2: utility gaps of feasible alternatives (alpha={alpha}, beta={beta})")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "exp2_utility_gaps")


def main() -> None:
    """Run all checks of Experiment 2 and save tables, metrics and the figure."""
    started = time.time()
    identities = save_table(identity_study(), "exp2_identities")
    tameness, aggregates = tameness_and_aggregates()
    tameness = save_table(tameness, "exp2_tameness")
    aggregates = save_table(aggregates, "exp2_aggregates")
    optimality = save_table(optimality_study(), "exp2_optimality")
    dual = save_table(dual_checks(), "exp2_dual")
    plot_gaps(optimality)

    alternatives = optimality[optimality["strategy"] != "candidate (Theorem 3.8)"]
    candidate = optimality[optimality["strategy"] == "candidate (Theorem 3.8)"]
    finest = identities[identities["dt"] == identities["dt"].min()]
    by_endowment = {}
    for (endowment, quantity), part in identities.groupby(["endowment", "quantity"]):
        means = part.groupby("dt")["mean_over_paths"].mean()
        order = convergence_order(means.index.to_numpy(), means.to_numpy())
        by_endowment[f"order {quantity} ({endowment})"] = None if np.isnan(order) else order
        by_endowment[f"finest max {quantity} ({endowment})"] = finest.loc[
            (finest["endowment"] == endowment) & (finest["quantity"] == quantity),
            "max_over_paths"].max()
    save_metrics({
        **by_endowment,
        "n_alternative_cases": len(alternatives),
        "alternatives_with_positive_gap": int((alternatives["relative_gap"] > 0).sum()),
        "min_relative_gap": alternatives["relative_gap"].min(),
        "min_gap_in_standard_errors": (alternatives["relative_gap"]
                                       / alternatives["gap_se"].replace(0, np.nan)).min(),
        # Strategies with deterministic budgets carry quadrature error only.
        "max_budget_excess_in_standard_errors_random_budgets": (
            (alternatives["budget"] - 1.0) / alternatives["budget_se"])[
                alternatives["budget_se"] > config.E2_DETERMINISTIC_SE].max(),
        "max_budget_excess_deterministic_budgets": (
            alternatives["budget"] - 1.0)[
                alternatives["budget_se"] <= config.E2_DETERMINISTIC_SE].max(),
        "max_budget_of_alternatives": alternatives["budget"].max(),
        "candidate_max_abs_budget_error": (candidate["budget"] - 1.0).abs().max(),
        "max_abs_candidate_vs_dual": dual["relative_difference"].abs().max(),
        "inverse_marginal_max_rel_error": dual["inverse_marginal_max_rel_error"].max(),
        "max_aggregate_residual": aggregates[[
            "xi_minus_L_vs_eta_over_H", "c_vs_gamma_eta_over_H"]].max().max(),
        "runtime_seconds": round(time.time() - started, 1),
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }, "exp2_metrics")
    print(tameness.to_string())
    print(aggregates.to_string())


if __name__ == "__main__":
    main()
