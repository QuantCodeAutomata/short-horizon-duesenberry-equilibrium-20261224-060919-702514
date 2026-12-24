"""Constant-coefficient market, endowment structures and financing identities (Section 3)."""

import numpy as np

from src import config
from src.numerics import cumulative_sum, cumulative_trapezoid

ENDOWMENT_KINDS = ("bond", "state_price")


def state_price(t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """H_t = exp(-r t) Z_t with Z_t = exp(-theta W_t - theta^2 t / 2), Eq. (10)."""
    theta, r = config.THETA, config.RATE
    return np.exp(-theta * w - (r + 0.5 * theta**2) * t)


def smooth_market_kappa() -> float:
    """kappa = theta / sigma solving kappa sigma = theta (Condition 2.13)."""
    return config.THETA / config.STOCK_VOL


def endowment(
    kind: str, t: np.ndarray, H: np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Endowment rate Q, current value of future endowments L and hedging portfolio varpi.

    "bond": Q = q e^{-at}, L = -q e^{-at}/(a+r), varpi = 0 (financed by the bond).
    "state_price": Q = q e^{-at}/H, L = -q e^{-at}/(aH), varpi = q e^{-at} theta/(a H sigma);
    H L is deterministic and bounded, so the structure is state-tame.
    """
    a, r = config.ENDOWMENT_DECAY, config.RATE
    decayed = q * np.exp(-a * t)
    if kind == "bond":
        Q = np.broadcast_to(decayed, np.broadcast_shapes(decayed.shape, H.shape))
        L = np.broadcast_to(-decayed / (a + r), Q.shape)
        return Q, L, np.zeros_like(Q)
    if kind == "state_price":
        Q = decayed / H
        L = -decayed / (a * H)
        return Q, L, -L * config.THETA / config.STOCK_VOL
    raise ValueError(f"unknown endowment kind {kind!r}; expected one of {ENDOWMENT_KINDS}")


def financing_residual(
    t: np.ndarray, dw: np.ndarray, xi: np.ndarray, c: np.ndarray, Q: np.ndarray, pi: np.ndarray
) -> np.ndarray:
    """Residual of the financing identity (13) with left-point sums.

    B^{-1} xi_t - xi_0 - int B^{-1}(Q - c) du - int B^{-1} pi sigma dW
    - int B^{-1} pi (b + delta - r) du, with b + delta - r = sigma theta (Eq. 9).
    t, dw, xi, c, Q, pi are broadcastable with time on axis 0.
    """
    discount = np.exp(-config.RATE * t)
    dt = np.diff(t, axis=0)
    excess = dt * config.THETA
    increments = discount[:-1] * (
        (Q - c)[:-1] * dt + pi[:-1] * config.STOCK_VOL * (dw + excess))
    return discount * xi - xi[0] - cumulative_sum(increments)


def deflated_residual(
    t: np.ndarray, dw: np.ndarray, H: np.ndarray, xi: np.ndarray, c: np.ndarray,
    Q: np.ndarray, pi: np.ndarray,
) -> np.ndarray:
    """Residual of the deflated identity (15).

    H xi + int H (c - Q) du - xi_0 - int H (pi sigma - xi theta) dW.
    """
    dt = np.diff(t, axis=0)
    drift = cumulative_trapezoid(H * (c - Q), dt.reshape(-1))
    integrand = H * (pi * config.STOCK_VOL - xi * config.THETA)
    return H * xi + drift - xi[0] - cumulative_sum(integrand[:-1] * dw)
