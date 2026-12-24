"""Rolling short-horizon construction and its vanishing-mesh limit (Section 4)."""

import numpy as np

from src import config
from src.flows import brownian_flow_1d
from src.market import smooth_market_kappa, state_price
from src.numerics import cumulative_trapezoid


def impatience_field(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """gamma(x) = lo + (hi - lo)(1 + tanh x)/2 (bounded, smooth; Assumption 3.7)."""
    return lo + (hi - lo) * 0.5 * (1.0 + np.tanh(x))


def limit_processes(t: np.ndarray, w: np.ndarray, types: np.ndarray, wealth: np.ndarray) -> dict:
    """H, gamma(phi), int gamma du and account (xi - L) of Theorem 4.2.

    t: (n_t,), w: (n_t, n_paths); type-level arrays have shape (n_t, n_paths, n_types).
    """
    phi = brownian_flow_1d(types, t, w, config.E3_FLOW_DRIFT, config.E3_FLOW_VOL)
    gamma = impatience_field(phi, config.E3_GAMMA_LO, config.E3_GAMMA_HI)
    integral = cumulative_trapezoid(gamma, np.diff(t))
    H = state_price(t[:, None], w)
    account = np.exp(-integral) * wealth / H[:, :, None]
    return {"H": H, "gamma": gamma, "integral": integral, "account": account,
            "consumption": gamma * account}


def rolling_recursion(
    t: np.ndarray, H: np.ndarray, gamma: np.ndarray, wealth: np.ndarray, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Recursions of Definition 4.1 on the partition of every ``stride``-th grid node.

    On [s_k, s_{k+1}]: xi - L = e^{-(t-s_k) gamma(phi_{s_k})} H_{s_k,t}^{-1} (xi - L)_{s_k},
    c = gamma(phi_{s_k}) (xi - L). Returns (account, consumption) on the grid ``t``;
    at a node s_k < T the consumption uses the impatience frozen at s_k.
    """
    n_t = t.size
    if (n_t - 1) % stride:
        raise ValueError("the partition must end at the last grid node")
    account = np.empty_like(gamma)
    consumption = np.empty_like(gamma)
    account[0] = wealth / H[0, :, None]
    for start in range(0, n_t - 1, stride):
        block = slice(start, start + stride + 1)
        frozen = gamma[start]
        decay = np.exp(-(t[block] - t[start])[:, None, None] * frozen[None])
        account[block] = account[start] * decay * (H[start] / H[block])[:, :, None]
        consumption[block] = frozen * account[block]
    return account, consumption


def convergence_errors(t: np.ndarray, limit: dict, wealth: np.ndarray, stride: int) -> dict:
    """Per-path errors of the partition processes against the limit of Theorem 4.2.

    Errors are maxima over types and grid times (``nodes``: partition nodes before T,
    where the frozen impatience equals the current one). pi differs from
    (xi - L) kappa only by the common varpi.
    """
    account, consumption = rolling_recursion(t, limit["H"], limit["gamma"], wealth, stride)
    difference = np.abs(account - limit["account"])
    rel_consumption = np.abs(consumption / limit["consumption"] - 1.0)
    frozen_discount = account * limit["H"][:, :, None] / wealth
    return {
        "xi_abs": difference.max(axis=(0, 2)),
        "account_rel": (difference / limit["account"]).max(axis=(0, 2)),
        "consumption_rel": rel_consumption.max(axis=(0, 2)),
        "consumption_rel_nodes": rel_consumption[:-1:stride].max(axis=(0, 2)),
        "consumption_rel_time_avg": rel_consumption.mean(axis=0).max(axis=1),
        "pi_abs": smooth_market_kappa() * difference.max(axis=(0, 2)),
        "discount_factor_abs": np.abs(
            frozen_discount - np.exp(-limit["integral"])).max(axis=(0, 2)),
    }


def aggregate_identities(t: np.ndarray, limit: dict, weights: np.ndarray,
                         wealth: np.ndarray) -> dict[str, np.ndarray]:
    """Corollary 4.3: eta, -d eta/dt three ways, and the aggregate wealth and portfolio.

    Returns per-path sup-norm relative residuals.
    """
    kappa = smooth_market_kappa()
    discount = np.exp(-limit["integral"])
    eta = discount @ (weights * wealth)
    loading = (limit["gamma"] * discount) @ (weights * wealth)
    numeric = -np.gradient(eta, t, axis=0)
    H = limit["H"]
    consumption = limit["consumption"] @ weights
    account = limit["account"] @ weights
    pi = (limit["account"] * kappa) @ weights
    return {
        "loading_vs_consumption": np.abs(H * consumption / loading - 1.0).max(axis=0),
        "loading_vs_derivative": np.abs(numeric / loading - 1.0)[1:-1].max(axis=0),
        "wealth_identity": np.abs(account * H / eta - 1.0).max(axis=0),
        "portfolio_identity": np.abs(pi * H / (eta * kappa) - 1.0).max(axis=0),
        "eta_max_increase": np.diff(eta, axis=0).max(axis=0),
    }
