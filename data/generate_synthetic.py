"""Synthetic inputs of the theoretical experiments: Brownian paths and population grids."""

import numpy as np


def brownian_increments(
    seed: int | tuple[int, ...], n_paths: int, n_steps: int, n_dim: int, dt: float
) -> np.ndarray:
    """Brownian increments dW of shape (n_steps, n_paths, n_dim), N(0, dt) i.i.d.

    The same array drives every household type, which gives the common-noise flow.
    """
    if min(n_paths, n_steps, n_dim) < 1 or dt <= 0:
        raise ValueError("n_paths, n_steps, n_dim must be >= 1 and dt > 0")
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_steps, n_paths, n_dim)) * np.sqrt(dt)


def coarsen(dw: np.ndarray, factor: int) -> np.ndarray:
    """Sum consecutive fine increments so coarse grids share the same Brownian path."""
    if factor < 1 or dw.shape[0] % factor:
        raise ValueError("factor must divide the number of steps")
    return dw.reshape(dw.shape[0] // factor, factor, *dw.shape[1:]).sum(axis=1)


def box_grid_population(limit: float, n_points: int, dim: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint grid on [-limit, limit]^dim with weights g(x) dx for a standard normal g."""
    cell = 2.0 * limit / n_points
    axis = -limit + cell * (np.arange(n_points) + 0.5)
    points = np.stack(np.meshgrid(*([axis] * dim), indexing="ij"), axis=-1).reshape(-1, dim)
    density = np.exp(-0.5 * np.sum(points**2, axis=1)) / (2.0 * np.pi) ** (dim / 2)
    return points, density * cell**dim


def gaussian_grid_population(
    limit: float, n_points: int, std: float, dim: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Equally spaced grid on [-limit, limit]^dim with normalised Gaussian weights."""
    axis = np.linspace(-limit, limit, n_points)
    points = np.stack(np.meshgrid(*([axis] * dim), indexing="ij"), axis=-1).reshape(-1, dim)
    weights = np.exp(-0.5 * np.sum(points**2, axis=1) / std**2)
    return points, weights / weights.sum()


def discrete_population(points: tuple, weights: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Atoms (m, d) and weights (m,) of mu = sum w_i delta_{x_i}."""
    atoms = np.asarray(points, dtype=float)
    if atoms.ndim == 1:
        atoms = atoms[:, None]
    mass = np.asarray(weights, dtype=float)
    if mass.shape != (atoms.shape[0],) or np.any(mass < 0):
        raise ValueError("weights must be non-negative, one per atom")
    return atoms, mass
