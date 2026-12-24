"""Optimal consumption and investment for isoelastic preferences (Section 3, Theorem 3.8)."""

from collections.abc import Callable

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

from src import config
from src.numerics import cumulative_trapezoid


def impatience(alpha: float, beta: float) -> float:
    """Effective impatience gamma = beta / (1 - alpha) (Definition 3.6)."""
    if not (0 < alpha < 1 and 0 < beta < 1):
        raise ValueError("alpha and beta must lie in (0, 1)")
    return beta / (1.0 - alpha)


def utility1(t: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """U1(t, y) = c e^{-beta t} y^alpha."""
    return config.E2_UTILITY_SCALE * np.exp(-beta * t) * np.power(y, alpha)


def utility2(t: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """U2(t, y) = c ((1 - alpha)/beta)^{1 - alpha} e^{-beta t} y^alpha."""
    return ((1.0 - alpha) / beta) ** (1.0 - alpha) * utility1(t, y, alpha, beta)


def inverse_marginal1(t: float, z: float, alpha: float, beta: float) -> float:
    """I1(t, z) = (c alpha e^{-beta t} / z)^{1/(1 - alpha)}."""
    return (config.E2_UTILITY_SCALE * alpha * np.exp(-beta * t) / z) ** (1.0 / (1.0 - alpha))


def inverse_marginal2(t: float, z: float, alpha: float, beta: float) -> float:
    """I2(t, z) = gamma^{-1} I1(t, z)."""
    return inverse_marginal1(t, z, alpha, beta) / impatience(alpha, beta)


def inverse_marginal_numeric(t: float, z: float, alpha: float, beta: float, final: bool) -> float:
    """Root of U'(x) = z found with Brent's method, to cross-check the closed forms."""
    scale = config.E2_UTILITY_SCALE * alpha * np.exp(-beta * t)
    if final:
        scale *= ((1.0 - alpha) / beta) ** (1.0 - alpha)
    log_gap = lambda u: np.log(scale) + (alpha - 1.0) * u - np.log(z)
    return float(np.exp(brentq(log_gap, -200.0, 200.0, xtol=1e-14)))


def symbolic_time_consistency(alpha: float, beta: float) -> float:
    """Simplified residual of I2(T',z) - I2(T,z) - int_{T'}^{T} I1(s,z) ds (Definition 3.3)."""
    s, t0, t1, z = sp.symbols("s t0 t1 z", positive=True)
    a, b = sp.Rational(str(alpha)), sp.Rational(str(beta))
    gamma = b / (1 - a)
    constant = (config.E2_UTILITY_SCALE * a / z) ** (1 / (1 - a))
    i1 = constant * sp.exp(-gamma * s)
    i2 = lambda t: constant * sp.exp(-gamma * t) / gamma
    residual = i2(t0) - i2(t1) - sp.integrate(i1, (s, t0, t1))
    return sp.simplify(residual)


def value_function(y: float, alpha: float, beta: float) -> float:
    """Candidate value c gamma^{alpha-1} y^alpha, identical for every horizon."""
    return config.E2_UTILITY_SCALE * impatience(alpha, beta) ** (alpha - 1.0) * y**alpha


def dual_value(y: float, horizon: float, alpha: float, beta: float) -> float:
    """E[int U1(t, I1(t,z*)) dt + U2(T, I2(T,z*))] with X(0, z*) = y, by quadrature."""
    gamma = impatience(alpha, beta)
    z_star = config.E2_UTILITY_SCALE * alpha * (gamma * y) ** (alpha - 1.0)
    running = quad(
        lambda t: utility1(t, inverse_marginal1(t, z_star, alpha, beta), alpha, beta),
        0.0, horizon, epsabs=1e-14, epsrel=1e-13)[0]
    terminal = utility2(horizon, inverse_marginal2(horizon, z_star, alpha, beta), alpha, beta)
    return float(running + terminal)


def consumption_policy(
    H: np.ndarray, L: np.ndarray, varpi: np.ndarray, y: np.ndarray,
    impatience_integral: np.ndarray, gamma: np.ndarray, kappa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xi, c, pi) of Theorem 3.8 / Theorem 4.2 given int_0^t gamma du.

    xi = L + e^{-A} H^{-1} y, c = gamma e^{-A} H^{-1} y, pi = e^{-A} H^{-1} y kappa - varpi.
    """
    account = np.exp(-impatience_integral) * y / H
    return L + account, gamma * account, account * kappa - varpi


def proportional_account(
    t: np.ndarray, w: np.ndarray, stock_multiple: float, consumption_multiple: float, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """(H c, H xi^C) per unit y for pi^C = m xi^C kappa and c = lambda gamma xi^C.

    H xi^C = exp(-lambda gamma t - (m-1)^2 theta^2 t/2 + (m-1) theta W_t).
    """
    tilt = (stock_multiple - 1.0) * config.THETA
    wealth = np.exp(-consumption_multiple * gamma * t - 0.5 * tilt**2 * t + tilt * w)
    return consumption_multiple * gamma * wealth, wealth


def proportional_value(
    horizon: float, stock_multiple: float, consumption_multiple: float, alpha: float, beta: float
) -> float:
    """Closed-form expected utility per unit y^alpha of a proportional strategy."""
    gamma = impatience(alpha, beta)
    lam = consumption_multiple
    penalty = 0.5 * alpha * (1.0 - alpha) * ((stock_multiple - 1.0) * config.THETA) ** 2
    rate = beta + alpha * lam * gamma + penalty
    scale = config.E2_UTILITY_SCALE
    running = scale * (lam * gamma) ** alpha * -np.expm1(-rate * horizon) / rate
    terminal = scale * ((1.0 - alpha) / beta) ** (1.0 - alpha) * np.exp(-rate * horizon)
    return float(running + terminal)


def budget_quadrature_bias(t: np.ndarray, rate: float) -> float:
    """Trapezoidal error of int_0^T E[H c] dt for E[H c_t] = rate e^{-rate t} per unit y.

    Proportional strategies have rate = lambda gamma.  The bond-financed recursion keeps
    int H c + H_T xi_T equal to the candidate's discrete budget in expectation, so its
    rate is gamma.  Subtracting this term leaves a budget with no time-step bias.
    """
    mean = rate * np.exp(-rate * t)
    return float(cumulative_trapezoid(mean, np.diff(t))[-1] + np.expm1(-rate * t[-1]))


def bond_adjusted_account(
    t: np.ndarray, w: np.ndarray, factor: Callable[[np.ndarray], np.ndarray], gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """(H c~, H xi~^C) per unit y for c~ = factor(t) c with the difference held in bonds.

    The stock position is the candidate's. At the first grid date on which the account
    falls below the fraction E2_ACCOUNT_FLOOR of the candidate account, the consumer
    switches for good to pi^C = xi^C kappa, c = gamma xi^C, so the account stays
    positive and no wealth is created by truncation. t: (n_t,), w: (n_t, n_paths).
    """
    dt = np.diff(t)
    rate = factor(t)
    decay = np.exp(-gamma * t)
    saving = (1.0 - rate) * gamma * decay
    growth = np.exp(-config.THETA * np.diff(w, axis=0) - 0.5 * config.THETA**2 * dt[:, None])
    bond = np.zeros_like(w)
    for k in range(dt.size):
        bond[k + 1] = growth[k] * (bond[k] + 0.5 * dt[k] * saving[k]) + 0.5 * dt[k] * saving[k + 1]
    account = decay[:, None] + bond
    breached = account < config.E2_ACCOUNT_FLOOR * decay[:, None]
    switch = np.where(breached.any(axis=0), breached.argmax(axis=0), t.size)
    switched = np.arange(t.size)[:, None] >= switch[None, :]
    at_switch = account[np.minimum(switch, t.size - 1), np.arange(w.shape[1])]
    frozen = at_switch * np.exp(-gamma * (t[:, None] - t[np.minimum(switch, t.size - 1)]))
    account = np.where(switched, frozen, account)
    planned = (rate * gamma * decay)[:, None]
    consumption = np.where(switched, gamma * frozen, planned)
    # Both one-sided rates at the switch node make the trapezoidal rule exact across the jump.
    at_node = np.arange(t.size)[:, None] == switch[None, :]
    consumption = np.where(at_node, 0.5 * (planned + gamma * frozen), consumption)
    return consumption, account


def path_utility_and_budget(
    t: np.ndarray, Hc: np.ndarray, Hw: np.ndarray, alpha: float, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-path utility int U1(t, Hc) dt + U2(T, Hw_T) and budget int Hc dt + Hw_T."""
    steps = np.diff(t)
    tt = t[:, None] if Hc.ndim == 2 else t
    utility = cumulative_trapezoid(utility1(tt, Hc, alpha, beta), steps)[-1]
    utility = utility + utility2(t[-1], Hw[-1], alpha, beta)
    budget = cumulative_trapezoid(Hc, steps)[-1] + Hw[-1]
    return utility, budget
