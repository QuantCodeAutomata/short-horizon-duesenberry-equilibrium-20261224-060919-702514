"""Population weights, cocycle identities and pathwise aggregation (Section 2).

The flow phi solves Eq. (1) with constant diffusion and an OU drift; every identity is
evaluated on Euler meshes taken from one fine Brownian path, so a restart at a date off
the mesh uses a shifted grid and leaves a discretization residual that must vanish.
"""

from typing import NamedTuple

import numpy as np
import sympy as sp

from src import config
from src.flows import euler_endpoint, euler_maruyama, ou_drift, segment_increments
from src.numerics import cumulative_sum, cumulative_trapezoid

DIFFUSION = config.E1_VOL * np.eye(2)
DRIFT = ou_drift(config.E1_THETA, config.E1_MEAN)


def growth_rate(x: np.ndarray) -> np.ndarray:
    """Population growth rate h(x) = h0 + h1 tanh(x1) (bounded, smooth)."""
    return config.E1_H0 + config.E1_H1 * np.tanh(x[..., 0])


def borel_indicators(x: np.ndarray) -> np.ndarray:
    """Indicators of the test sets B (half-plane, box, disc), shape (..., 3)."""
    half_plane = x[..., 0] > 0.0
    box = np.max(np.abs(x), axis=-1) <= 0.5
    disc = (x[..., 0] - 0.5) ** 2 + x[..., 1] ** 2 < 0.36
    return np.stack([half_plane, box, disc], axis=-1).astype(float)


def _build_test_function() -> dict:
    """f(t,x) = e^{-kt} sin(x1) exp(-|x|^2/4) and its derivatives (symbolic).

    The Gaussian factor makes every combination in Proposition 2.8(ii) Lipschitz
    even though the OU drift is unbounded.
    """
    t, x1, x2 = sp.symbols("t x1 x2", real=True)
    f = sp.exp(-sp.Float(config.E1_F_DECAY) * t) * sp.sin(x1) * sp.exp(-(x1**2 + x2**2) / 4)
    exprs = {
        "f": f, "ft": sp.diff(f, t),
        "f1": sp.diff(f, x1), "f2": sp.diff(f, x2),
        "f11": sp.diff(f, x1, 2), "f12": sp.diff(f, x1, x2), "f22": sp.diff(f, x2, 2),
    }
    return {name: sp.lambdify((t, x1, x2), expr, "numpy") for name, expr in exprs.items()}


TEST_FUNCTION = _build_test_function()


def test_field(name: str, t: np.ndarray | float, x: np.ndarray) -> np.ndarray:
    """Evaluate f or a derivative at time(s) t and states x (..., 2)."""
    return TEST_FUNCTION[name](t, x[..., 0], x[..., 1])


class Segment(NamedTuple):
    """Flow from a fine-grid index to another on an Euler mesh of the given stride."""

    path: np.ndarray  # (m+1, n_paths, n_types, 2)
    times: np.ndarray  # (m+1,) calendar times of the nodes
    dw: np.ndarray  # (m, n_paths, 2)
    steps: np.ndarray  # (m,)
    weight: np.ndarray  # Lambda_{start,node}, (m+1, n_paths, n_types)


def flow_segment(
    x0: np.ndarray, dw_fine: np.ndarray, start: int, end: int, stride: int, dt_fine: float
) -> Segment:
    """phi_{start,u}(x0) and Lambda_{start,u} (Definition 2.3) at the mesh nodes u."""
    dw, steps = segment_increments(dw_fine, start, end, stride, dt_fine)
    path = euler_maruyama(x0, DRIFT, DIFFUSION, dw, steps)
    times = start * dt_fine + np.concatenate([[0.0], np.cumsum(steps)])
    weight = np.exp(cumulative_trapezoid(growth_rate(path), steps))
    return Segment(path, times, dw, steps, weight)


def flow_cocycles(
    dw_fine: np.ndarray,
    stride: int,
    times: tuple[int, int, int],
    points: np.ndarray,
    weights: np.ndarray,
    dt_fine: float,
) -> dict[str, np.ndarray]:
    """Per-path residuals of the flow property and Eqs. (3)-(5) for (r, s, t).

    ``times`` are fine-grid indices. ``strong_error`` compares phi_{r,t} on the mesh
    with the reference flow on the fine grid.
    """
    r, s, t = times
    direct = flow_segment(points, dw_fine, r, t, stride, dt_fine)
    first = flow_segment(points, dw_fine, r, s, stride, dt_fine)
    second = flow_segment(first.path[-1], dw_fine, s, t, stride, dt_fine)
    reference = euler_endpoint(points, DRIFT, DIFFUSION, dw_fine[r:t], dt_fine)

    end_direct, end_composed = direct.path[-1], second.path[-1]
    weight_direct = direct.weight[-1]
    weight_composed = first.weight[-1] * second.weight[-1]
    in_direct, in_composed = borel_indicators(end_direct), borel_indicators(end_composed)
    kernel_direct = weight_direct[..., None] * in_direct
    kernel_composed = weight_composed[..., None] * in_composed
    measure_direct = np.einsum("pmb,m->pb", kernel_direct, weights)
    measure_composed = np.einsum("pmb,m->pb", kernel_composed, weights)
    return {
        "flow": np.abs(end_direct - end_composed).max(axis=(1, 2)),
        "strong_error": np.abs(end_direct - reference).max(axis=(1, 2)),
        "weight_cocycle": np.abs(weight_direct - weight_composed).max(axis=1),
        "kernel_cocycle": np.abs(kernel_direct - kernel_composed).max(axis=(1, 2)),
        "indicator_mismatch": (in_direct != in_composed).mean(axis=(1, 2)),
        "measure_cocycle": np.abs(measure_direct - measure_composed).max(axis=1) / weights.sum(),
    }


def restart_identity(
    dw_fine: np.ndarray,
    stride: int,
    t: int,
    u: int,
    points: np.ndarray,
    weights: np.ndarray,
    dt_fine: float,
) -> np.ndarray:
    """Per-path |LHS - RHS| of the restart identity, Eq. (6), at fine indices (t, u).

    psi_{s,t}(x) = f(t, phi_{s,t}(x)) Lambda_{s,t}(x); mu_t is the image measure with
    atoms phi_{0,t}(x_i) and masses w_i Lambda_{0,t}(x_i).
    """
    population = flow_segment(points, dw_fine, 0, t, stride, dt_fine)
    restarted = flow_segment(population.path[-1], dw_fine, t, t + u, stride, dt_fine)
    calendar = flow_segment(points, dw_fine, 0, t + u, stride, dt_fine)
    date = (t + u) * dt_fine
    lhs = np.sum(
        weights * population.weight[-1]
        * test_field("f", date, restarted.path[-1]) * restarted.weight[-1], axis=1)
    rhs = np.sum(weights * test_field("f", date, calendar.path[-1]) * calendar.weight[-1], axis=1)
    return np.abs(lhs - rhs)


def aggregation_formula(
    dw_fine: np.ndarray, stride: int, points: np.ndarray, weights: np.ndarray, dt_fine: float
) -> dict[str, np.ndarray]:
    """Pathwise check of the Ito aggregation formula, Eq. (7) of Proposition 2.8.

    The right side uses left-point sums; ``covariation`` compares the realized
    covariation of the aggregate with W^k against the integrated diffusion term.
    """
    seg = flow_segment(points, dw_fine, 0, dw_fine.shape[0], stride, dt_fine)
    t = seg.times[:, None, None]
    a = DIFFUSION @ DIFFUSION.T
    lhs = np.einsum("kpm,m->kp", test_field("f", t, seg.path), weights)
    x, tl = seg.path[:-1], t[:-1]
    grad = np.stack([test_field("f1", tl, x), test_field("f2", tl, x)], axis=-1)
    drift = (
        test_field("ft", tl, x)
        + np.sum(DRIFT(x) * grad, axis=-1)
        + 0.5 * (a[0, 0] * test_field("f11", tl, x) + 2 * a[0, 1] * test_field("f12", tl, x)
                 + a[1, 1] * test_field("f22", tl, x))
    )
    drift = np.einsum("kpm,m->kp", drift, weights)
    diffusion = np.einsum("kpmi,ij,m->kpj", grad, DIFFUSION, weights)
    finite_variation = cumulative_sum(drift * seg.steps[:, None])
    martingale = cumulative_sum(np.sum(diffusion * seg.dw, axis=-1))
    residual = lhs - lhs[0] - finite_variation - martingale
    realized = np.sum(np.diff(lhs, axis=0)[..., None] * seg.dw, axis=0)
    predicted = np.sum(diffusion * seg.steps[:, None, None], axis=0)
    return {
        "ito_residual": np.abs(residual).max(axis=0),
        "stochastic_term": np.abs(martingale).max(axis=0),
        "covariation_error": np.abs(realized - predicted).max(axis=1),
        "covariation_size": np.abs(predicted).max(axis=1),
    }


def per_capita_coefficients(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """psi_bar_0(x), a(x) and b(x) of the Assumption 2.7 field."""
    initial = 1.0 + 0.5 * np.tanh(x[..., 0])
    a = np.cos(x[..., 0])
    b = np.stack([0.2 + 0.3 * np.sin(x[..., 1]), 0.2 * np.cos(x[..., 0])], axis=-1)
    return initial, a, b


def per_capita_field(seg: Segment, initial: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """psi_bar along a segment with zeta_u = e^{-u} and v_u = (1, 1) (Assumption 2.7).

    Returns psi_bar at the nodes and its drift and diffusion at the left points.
    """
    x = seg.path[:-1]
    _, a, b = per_capita_coefficients(x)
    zeta = np.exp(-config.E1_ZETA_DECAY * seg.times[:-1])[:, None, None]
    drift = zeta * a
    increments = drift * seg.steps[:, None, None] + np.einsum("kpmj,kpj->kpm", b, seg.dw)
    psi = initial + cumulative_sum(increments)
    return psi, drift, b


def aggregate_semimartingale(
    dw_fine: np.ndarray, stride: int, points: np.ndarray, weights: np.ndarray, dt_fine: float
) -> dict[str, np.ndarray]:
    """Drift and diffusion of the aggregate psi^mu against Proposition 2.9."""
    seg = flow_segment(points, dw_fine, 0, dw_fine.shape[0], stride, dt_fine)
    initial = per_capita_coefficients(np.broadcast_to(points, seg.path.shape[1:]))[0]
    psi, field_drift, b = per_capita_field(seg, initial)
    aggregate = np.einsum("kpm,m->kp", seg.weight * psi, weights)
    weight, x = seg.weight[:-1], seg.path[:-1]
    drift = np.einsum("kpm,m->kp", weight * (field_drift + growth_rate(x) * psi[:-1]), weights)
    diffusion = np.einsum("kpm,kpmj,m->kpj", weight, b, weights)
    finite_variation = cumulative_sum(drift * seg.steps[:, None])
    martingale = cumulative_sum(np.sum(diffusion * seg.dw, axis=-1))
    change = aggregate - aggregate[0]
    realized = np.sum(np.diff(aggregate, axis=0)[..., None] * seg.dw, axis=0)
    predicted = np.sum(diffusion * seg.steps[:, None, None], axis=0)
    return {
        "semimartingale_residual": np.abs(change - finite_variation - martingale).max(axis=0),
        # Drift recovered by removing the predicted martingale from the finite differences.
        "drift_error": np.abs(change[-1] - martingale[-1] - finite_variation[-1]),
        "drift_size": np.abs(finite_variation[-1]),
        "diffusion_error": np.abs(realized - predicted).max(axis=1),
        "diffusion_size": np.abs(predicted).max(axis=1),
    }


def restarted_aggregate(
    dw_fine: np.ndarray, stride: int, t: int, points: np.ndarray, weights: np.ndarray,
    dt_fine: float,
) -> np.ndarray:
    """Per-path sup over u of |psi^{mu_t}_{0,u} - psi^mu_{t+u}| (Corollary 2.10)."""
    end = dw_fine.shape[0]
    calendar = flow_segment(points, dw_fine, 0, end, stride, dt_fine)
    initial = per_capita_coefficients(np.broadcast_to(points, calendar.path.shape[1:]))[0]
    calendar_field = per_capita_field(calendar, initial)[0]
    aggregate = np.einsum("kpm,m->kp", calendar.weight * calendar_field, weights)

    population = flow_segment(points, dw_fine, 0, t, stride, dt_fine)
    state_value = per_capita_field(population, initial)[0][-1]
    restarted = flow_segment(population.path[-1], dw_fine, t, end, stride, dt_fine)
    restarted_field = per_capita_field(restarted, state_value)[0]
    restarted_sum = np.einsum(
        "kpm,pm->kp", restarted.weight * restarted_field, weights * population.weight[-1])
    calendar_nodes = np.append(np.arange(0, end, stride), end)
    restarted_nodes = np.append(np.arange(t, end, stride), end)
    # A restart date off the mesh shares only the terminal node with the calendar mesh.
    _, in_calendar, in_restart = np.intersect1d(
        calendar_nodes, restarted_nodes, return_indices=True)
    return np.abs(restarted_sum[in_restart] - aggregate[in_calendar]).max(axis=0)
