"""Brownian flows driven by common noise (Section 2, Eq. 1) on shared Brownian paths."""

from collections.abc import Callable

import numpy as np

Drift = Callable[[np.ndarray], np.ndarray]


def ou_drift(theta: float, mean: tuple[float, ...]) -> Drift:
    """Mean-reverting drift rho(x) = theta (mean - x)."""
    level = np.asarray(mean, dtype=float)
    return lambda x: theta * (level - x)


def segment_increments(
    dw_fine: np.ndarray, start: int, end: int, stride: int, dt_fine: float
) -> tuple[np.ndarray, np.ndarray]:
    """Increments of the mesh start, start+stride, ..., end taken from a fine path.

    ``dw_fine`` has shape (n_fine, n_paths, n); the last interval is partial when
    ``stride`` does not divide ``end - start``. Returns (increments, step lengths).
    """
    if not 0 <= start < end <= dw_fine.shape[0] or stride < 1:
        raise ValueError("need 0 <= start < end <= n_fine and stride >= 1")
    nodes = np.arange(start, end, stride)
    increments = np.add.reduceat(dw_fine[start:end], nodes - start, axis=0)
    steps = np.diff(np.append(nodes, end)) * dt_fine
    return increments, steps


def euler_maruyama(
    x0: np.ndarray, drift: Drift, diffusion: np.ndarray, dw: np.ndarray, dts: np.ndarray | float
) -> np.ndarray:
    """Euler-Maruyama flow with the same Brownian increments for every type.

    x0: (n_types, d) or (n_paths, n_types, d); dw: (n_steps, n_paths, n);
    diffusion: constant (d, n) matrix. Returns (n_steps+1, n_paths, n_types, d).
    """
    n_steps, n_paths = dw.shape[:2]
    steps = np.broadcast_to(np.asarray(dts, dtype=float), (n_steps,))
    state = np.broadcast_to(x0, (n_paths,) + x0.shape[-2:])
    path = np.empty((n_steps + 1,) + state.shape)
    path[0] = state
    shocks = dw @ np.asarray(diffusion, dtype=float).T
    for k in range(n_steps):
        path[k + 1] = path[k] + drift(path[k]) * steps[k] + shocks[k][:, None, :]
    return path


def euler_endpoint(
    x0: np.ndarray, drift: Drift, diffusion: np.ndarray, dw: np.ndarray, dts: np.ndarray | float
) -> np.ndarray:
    """Terminal value of ``euler_maruyama`` without storing the path (fine reference meshes)."""
    n_steps, n_paths = dw.shape[:2]
    steps = np.broadcast_to(np.asarray(dts, dtype=float), (n_steps,))
    state = np.broadcast_to(x0, (n_paths,) + x0.shape[-2:])
    shocks = dw @ np.asarray(diffusion, dtype=float).T
    for k in range(n_steps):
        state = state + drift(state) * steps[k] + shocks[k][:, None, :]
    return state


def brownian_flow_1d(x: np.ndarray, t: np.ndarray, w: np.ndarray, rho: float, vol: float) -> np.ndarray:
    """Explicit flow phi_{0,t}(x) = x + rho t + vol W_t, shape (n_t, n_paths, n_types)."""
    return x[None, None, :] + (rho * t[:, None] + vol * w)[:, :, None]
