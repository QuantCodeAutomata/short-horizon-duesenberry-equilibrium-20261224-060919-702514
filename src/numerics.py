"""Pathwise quadrature, realized-covariation and convergence-rate helpers."""

import numpy as np


def cumulative_trapezoid(values: np.ndarray, dt: float | np.ndarray) -> np.ndarray:
    """Trapezoidal integral along axis 0, starting at zero.

    ``dt`` is a scalar step or one step length per interval.
    """
    if values.shape[0] < 1:
        raise ValueError("values needs at least one time node")
    steps = np.broadcast_to(np.asarray(dt, dtype=float), (values.shape[0] - 1,))
    steps = steps.reshape((-1,) + (1,) * (values.ndim - 1))
    out = np.zeros_like(values, dtype=float)
    np.cumsum(0.5 * (values[1:] + values[:-1]) * steps, axis=0, out=out[1:])
    return out


def cumulative_sum(increments: np.ndarray) -> np.ndarray:
    """Running sum along axis 0 with a leading zero (left-point Ito or Riemann sums)."""
    out = np.zeros((increments.shape[0] + 1,) + increments.shape[1:])
    np.cumsum(increments, axis=0, out=out[1:])
    return out


def window_sums(increments: np.ndarray, window: int) -> np.ndarray:
    """Sums of consecutive blocks of ``window`` steps along axis 0."""
    if window < 1 or increments.shape[0] % window:
        raise ValueError("window must divide the number of steps")
    shape = (increments.shape[0] // window, window) + increments.shape[1:]
    return increments.reshape(shape).sum(axis=1)


def convergence_order(dts: np.ndarray, errors: np.ndarray) -> float:
    """Least-squares slope of log(error) against log(dt); nan if errors vanish."""
    dts, errors = np.asarray(dts, dtype=float), np.asarray(errors, dtype=float)
    if dts.size < 2 or np.any(errors <= 1e-13):
        return float("nan")
    return float(np.polyfit(np.log(dts), np.log(errors), 1)[0])
