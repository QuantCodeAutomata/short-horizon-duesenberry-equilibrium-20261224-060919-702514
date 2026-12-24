"""Primitives of the equilibrium economies and pathwise population series (Sections 4-5).

A single simulation routine serves Theorem 4.6 and Examples 5.1 and 5.3: it advances the
flow with shared Brownian increments and accumulates the population integrals eta,
-d eta/dt, aggregate income and the diffusion and drift terms of their Ito expansions.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import sympy as sp

from data.generate_synthetic import gaussian_grid_population
from src import config
from src.flows import ou_drift
from src.numerics import cumulative_sum


class Field(NamedTuple):
    """A smooth scalar field on R^d with its symbolic gradient and Hessian."""

    value: Callable[[np.ndarray], np.ndarray]
    gradient: Callable[[np.ndarray], np.ndarray]  # (..., d)
    hessian: Callable[[np.ndarray], np.ndarray]  # (..., d, d)


class Economy(NamedTuple):
    """Flow, impatience, income and population (mu = sum w_i delta_{x_i}, initial wealth y)."""

    drift: Callable[[np.ndarray], np.ndarray]
    diffusion: np.ndarray  # (d, n)
    impatience: Field
    income: Field
    points: np.ndarray  # (m, d)
    weights: np.ndarray  # (m,)
    wealth: np.ndarray  # (m,)


def smooth_field(expression: sp.Expr, symbols: tuple[sp.Symbol, ...]) -> Field:
    """Lambdify an expression and its first and second derivatives."""
    value = sp.lambdify(symbols, expression, "numpy")
    first = [sp.lambdify(symbols, sp.diff(expression, s), "numpy") for s in symbols]
    second = [[sp.lambdify(symbols, sp.diff(expression, a, b), "numpy") for b in symbols]
              for a in symbols]

    def evaluate(function: Callable, x: np.ndarray) -> np.ndarray:
        out = function(*np.moveaxis(x, -1, 0))
        return np.broadcast_to(out, x.shape[:-1])

    return Field(
        value=lambda x: evaluate(value, x),
        gradient=lambda x: np.stack([evaluate(f, x) for f in first], axis=-1),
        hessian=lambda x: np.stack(
            [np.stack([evaluate(f, x) for f in row], axis=-1) for row in second], axis=-2),
    )


def calibrate_wealth(impatience: Field, income: Field, points: np.ndarray,
                     weights: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Scale y = C shape so that int y gamma dmu = int I dmu (compatibility, Eq. 33)."""
    constant = np.sum(weights * income.value(points)) / np.sum(
        weights * shape * impatience.value(points))
    return constant * shape


def two_factor_economy() -> Economy:
    """Two-factor economy of Examples 5.1 and 5.3 (mean-reverting flow, n = d = 2)."""
    x1, x2 = sp.symbols("x1 x2", real=True)
    a1, a2 = config.INCOME_2D_COEF
    gamma = config.GAMMA_2D_BASE + config.GAMMA_2D_RANGE * (1 + sp.tanh(x1)) / 2
    income = sp.exp(a1 * x1 + a2 * x2)
    impatience_field, income_field = smooth_field(gamma, (x1, x2)), smooth_field(income, (x1, x2))
    points, weights = gaussian_grid_population(
        config.GRID_LIMIT_2D, config.GRID_POINTS_2D, config.GRID_STD_2D, dim=2)
    wealth = calibrate_wealth(
        impatience_field, income_field, points, weights, income_field.value(points))
    return Economy(
        ou_drift(config.FLOW_THETA_2D, config.FLOW_MEAN_2D), config.FLOW_VOL_2D * np.eye(2),
        impatience_field, income_field, points, weights, wealth)


def one_factor_economy() -> Economy:
    """One-factor economy of the existence construction (constant-coefficient flow)."""
    x = sp.symbols("x", real=True)
    lo, hi = config.E4_GAMMA_LO, config.E4_GAMMA_HI
    gamma = smooth_field(lo + (hi - lo) * (1 + sp.tanh(x)) / 2, (x,))
    income = smooth_field(config.E4_INCOME_LEVEL * sp.exp(config.E4_INCOME_COEF * x), (x,))
    points, weights = gaussian_grid_population(
        config.E4_GRID_LIMIT, config.E4_GRID_POINTS, config.GRID_STD_2D, dim=1)
    wealth = calibrate_wealth(
        gamma, income, points, weights, np.exp(config.E4_INCOME_COEF * points[:, 0]))
    drift = lambda state: np.full_like(state, config.E4_FLOW_DRIFT)
    return Economy(drift, np.array([[config.E4_FLOW_VOL]]), gamma, income, points, weights, wealth)


def population_series(
    economy: Economy, dw: np.ndarray, dt: float,
    observe: Callable[[int, np.ndarray, np.ndarray], dict] | None = None,
    with_ito: bool = True,
) -> dict[str, np.ndarray]:
    """Pathwise population integrals on the Euler grid.

    dw: (n_steps, n_paths, n). Returns arrays indexed (time, path[, n]):
    eta (Eq. 27), loading = -d eta/dt, income = I^mu, consumption = sum w gamma Z,
    diff_income = Sigma^I and diff_loading = Sigma^gamma (Eq. 47), drift_income and
    drift_loading (Ito drifts of I^mu and of -d eta/dt). ``observe(k, x, z)`` receives the
    states (paths, types, d) and z = e^{-int gamma} y and returns extra (paths,) series.
    ``with_ito=False`` keeps only eta, loading and income (long-horizon runs).
    """
    n_steps, n_paths = dw.shape[:2]
    mass, covariance = economy.weights, economy.diffusion @ economy.diffusion.T
    x = np.broadcast_to(economy.points, (n_paths,) + economy.points.shape).copy()
    integral = np.zeros((n_paths, economy.points.shape[0]))
    out: dict[str, np.ndarray] = {}

    def generator(field: Field) -> tuple[np.ndarray, np.ndarray]:
        """Ito drift and diffusion of field(phi_t(x))."""
        gradient, hessian = field.gradient(x), field.hessian(x)
        drift = np.sum(gradient * economy.drift(x), axis=-1)
        drift = drift + 0.5 * np.einsum("...ij,ij->...", hessian, covariance)
        return drift, gradient @ economy.diffusion

    for k in range(n_steps + 1):
        gamma = economy.impatience.value(x)
        income = economy.income.value(x)
        z = np.exp(-integral) * economy.wealth
        row = {"eta": z @ mass, "loading": (gamma * z) @ mass, "income": income @ mass}
        if with_ito:
            gamma_drift, gamma_diffusion = generator(economy.impatience)
            income_drift, income_diffusion = generator(economy.income)
            row.update({
                "diff_income": np.einsum("pmj,m->pj", income_diffusion, mass),
                "diff_loading": np.einsum("pmj,pm,m->pj", gamma_diffusion, z, mass),
                "drift_income": income_drift @ mass,
                "drift_loading": ((gamma_drift - gamma**2) * z) @ mass,
            })
        if observe is not None:
            row.update(observe(k, x, z))
        for name, value in row.items():
            if k == 0:
                out[name] = np.empty((n_steps + 1,) + value.shape)
            out[name][k] = value
        if k < n_steps:
            x_next = x + economy.drift(x) * dt + (dw[k] @ economy.diffusion.T)[:, None, :]
            integral += 0.5 * dt * (gamma + economy.impatience.value(x_next))
            x = x_next
    return out


def brownian_path(dw: np.ndarray) -> np.ndarray:
    """W on the grid from its increments, W_0 = 0."""
    return cumulative_sum(dw)
