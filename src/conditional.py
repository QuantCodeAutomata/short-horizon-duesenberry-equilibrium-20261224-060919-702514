"""Conditional expectations of the existence construction with a type-dependent share.

For phi_t(x) = x + rho t + varrho W_t and Q_t(x) = lambda(phi_t(x)) I(phi_t(x)),
E[int_t^inf H_u Q^mu_u du | F_t] = sum_i w_i Z_t(x_i) G_i(t, W_t), where
Z_t = e^{-int_0^t gamma} y, R_t = Q^mu_t / I^mu_t and each G_i solves the Feynman-Kac equation
d_t G + d_ww G / 2 - gamma_i G + gamma_i R = 0 (custom Crank-Nicolson solver).
"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_banded

from src import config
from src.population import Economy


class Solution(NamedTuple):
    """G on the (time, w, type) grid."""

    times: np.ndarray
    w: np.ndarray
    values: np.ndarray


def endowment_share(x: np.ndarray) -> np.ndarray:
    """lambda(x) = lambda + A tanh(x), in (0, 1)."""
    return config.E4_ENDOWMENT_SHARE + config.E4_SHARE_AMPLITUDE * np.tanh(x)


def state_coefficients(economy: Economy, t: float, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """gamma_i(t, w) as (w, types) and R(t, w) = Q^mu/I^mu as (w,)."""
    states = economy.points[None, :, :] + (config.E4_FLOW_DRIFT * t
                                           + config.E4_FLOW_VOL * w)[:, None, None]
    income = economy.income.value(states) * economy.weights
    ratio = np.sum(income * endowment_share(states[..., 0]), axis=1) / income.sum(axis=1)
    return economy.impatience.value(states), ratio


def solve_endowment_pde(economy: Economy, horizon: float) -> Solution:
    """Solve backwards from T + tail/gamma_lo with G = R there; keep the slices t <= horizon."""
    w = np.linspace(-config.E4_PDE_W_LIMIT, config.E4_PDE_W_LIMIT, config.E4_PDE_W_POINTS)
    dt, spacing = config.E4_PDE_DT, w[1] - w[0]
    n_w, n_types = w.size, economy.points.shape[0]
    keep = int(round(horizon / dt))
    steps = keep + int(round(config.E4_PDE_TAIL / config.E4_GAMMA_LO / dt))
    # Block-diagonal tridiagonal system, one block per type; Neumann boundaries.
    diffusion = 0.5 / spacing**2
    upper = np.full(n_w, diffusion)
    lower = upper.copy()
    upper[0], lower[-1] = 2 * diffusion, 2 * diffusion
    upper_band = np.tile(np.append(upper[:-1], 0.0), n_types)
    lower_band = np.tile(np.append(lower[1:], 0.0), n_types)
    centre = -2 * diffusion

    def source(n: int) -> tuple[np.ndarray, np.ndarray]:
        gamma, ratio = state_coefficients(economy, n * dt, w)
        return gamma.T.ravel(), (gamma * ratio[:, None]).T.ravel()

    gamma_next, forcing_next = source(steps)
    value = forcing_next / gamma_next
    stored = np.empty((keep + 1, n_types, n_w))
    bands = np.zeros((3, n_w * n_types))
    bands[0, 1:] = -0.5 * dt * upper_band[:-1]
    bands[2, :-1] = -0.5 * dt * lower_band[:-1]
    for n in range(steps - 1, -1, -1):
        gamma, forcing = source(n)
        explicit = (centre - gamma_next) * value
        explicit[:-1] += upper_band[:-1] * value[1:]
        explicit[1:] += lower_band[:-1] * value[:-1]
        bands[1] = 1.0 - 0.5 * dt * (centre - gamma)
        value = solve_banded(
            (1, 1), bands, value + 0.5 * dt * (explicit + forcing + forcing_next))
        gamma_next, forcing_next = gamma, forcing
        if n <= keep:
            stored[n] = value.reshape(n_types, n_w)
    return Solution(np.arange(keep + 1) * dt, w, stored.transpose(0, 2, 1))


def derivatives(solution: Solution) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """d_t, d_w and d_ww of G by central differences of the stored grid."""
    values, spacing = solution.values, solution.w[1] - solution.w[0]
    d_t = np.gradient(values, solution.times, axis=0, edge_order=2)
    d_w = np.gradient(values, spacing, axis=1)
    d_ww = np.gradient(d_w, spacing, axis=1)
    d_ww[:, 1:-1] = (values[:, 2:] - 2 * values[:, 1:-1] + values[:, :-2]) / spacing**2
    return d_t, d_w, d_ww


def interpolate(solution: Solution, table: np.ndarray, t: float, w: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of a (time, w, type) table at time t and states w, (paths, types)."""
    step_t, step_w = solution.times[1], solution.w[1] - solution.w[0]
    if t > solution.times[-1] + 1e-9 or np.abs(w).max() > solution.w[-1]:
        raise ValueError("state outside the PDE grid")
    i = min(int(t / step_t), solution.times.size - 2)
    a = t / step_t - i
    at_time = (1 - a) * table[i] + a * table[i + 1]
    position = (w - solution.w[0]) / step_w
    j = np.clip(position.astype(int), 0, solution.w.size - 2)
    b = (position - j)[:, None]
    return (1 - b) * at_time[j] + b * at_time[j + 1]
