"""Experiment 1: Brownian-flow population dynamics, cocycles and pathwise aggregation.

Checks the flow property, Eqs. (3)-(6), the aggregation formula of Eq. (7)
(Proposition 2.8), the semimartingale decomposition of Proposition 2.9 and the
restart property of Corollary 2.10. Run: python -m exp.exp1_flow_aggregation
"""

import argparse
import resource
import time

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from data.generate_synthetic import (box_grid_population, brownian_increments,
                                     discrete_population)
from src import aggregation, config
from src.flows import euler_endpoint
from src.numerics import convergence_order
from src.reporting import mesh_plot, save_metrics, save_table

REF = config.E1_REF_DT_EXPONENT
DT_FINE = 2.0**-REF


def index(t: float) -> int:
    """Fine-grid index of a date."""
    return int(round(t / DT_FINE))


def populations(n_grid: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Discrete and continuous population measures."""
    return {
        "discrete": discrete_population(config.E1_ATOMS, config.E1_ATOM_WEIGHTS),
        "continuous": box_grid_population(config.E1_GRID_LIMIT, n_grid),
    }


def identity_residuals(dw: np.ndarray, stride: int, points: np.ndarray,
                       weights: np.ndarray) -> dict[str, np.ndarray]:
    """Per-path residuals of all identities on one chunk of fine Brownian paths."""
    out: dict[str, np.ndarray] = {}
    for label, times in (("on-mesh", config.E1_FLOW_TIMES), ("off-mesh", config.E1_FLOW_TIMES_OFF)):
        res = aggregation.flow_cocycles(
            dw, stride, tuple(index(t) for t in times), points, weights, DT_FINE)
        out.update({f"{name} ({label})": value for name, value in res.items()})
    for label, pairs in (("on-mesh", config.E1_RESTART_PAIRS),
                         ("off-mesh", config.E1_RESTART_PAIRS_OFF)):
        errors = [aggregation.restart_identity(
            dw, stride, index(t), index(u), points, weights, DT_FINE) for t, u in pairs]
        out[f"restart identity Eq.6 ({label})"] = np.max(errors, axis=0)
    formula = aggregation.aggregation_formula(dw, stride, points, weights, DT_FINE)
    out.update({f"Eq.7 {name}": value for name, value in formula.items()})
    semi = aggregation.aggregate_semimartingale(dw, stride, points, weights, DT_FINE)
    out.update({f"Prop.2.9 {name}": value for name, value in semi.items()})
    for label, t in (("on-mesh", config.E1_RESTART_PAIRS[0][0]),
                     ("off-mesh", config.E1_RESTART_PAIRS_OFF[0][0])):
        out[f"Cor.2.10 restarted aggregate ({label})"] = aggregation.restarted_aggregate(
            dw, stride, index(t), points, weights, DT_FINE)
    return out


def mesh_study(label: str, n_paths: int, chunk: int, points: np.ndarray,
               weights: np.ndarray) -> list[dict]:
    """Mean and maximum residual over paths for every mesh dt = 2^-k."""
    collected: dict[int, dict[str, list]] = {k: {} for k in config.E1_DT_EXPONENTS}
    for start in range(0, n_paths, chunk):
        size = min(chunk, n_paths - start)
        dw = brownian_increments((config.SEED, 1, start), size, index(config.E1_HORIZON), 2, DT_FINE)
        for k in config.E1_DT_EXPONENTS:
            for name, value in identity_residuals(dw, 2 ** (REF - k), points, weights).items():
                collected[k].setdefault(name, []).append(value)
    rows = []
    for k, values in collected.items():
        for name, parts in values.items():
            all_paths = np.concatenate(parts)
            rows.append({"population": label, "quantity": name, "dt": 2.0**-k,
                         "n_paths": n_paths, "n_types": len(weights),
                         "mean_over_paths": all_paths.mean(), "max_over_paths": all_paths.max()})
    return rows


def orders(table: pd.DataFrame) -> list[dict]:
    """Empirical convergence order of every residual from its mean over paths."""
    rows = []
    for (population, quantity), part in table.groupby(["population", "quantity"], sort=False):
        part = part.sort_values("dt")
        rows.append({
            "population": population, "quantity": quantity,
            "order": convergence_order(part["dt"].to_numpy(), part["mean_over_paths"].to_numpy()),
            "error_finest": part["mean_over_paths"].iloc[0],
            "max_finest": part["max_over_paths"].iloc[0],
        })
    return rows


def homogeneity_samples(replication: int) -> list[np.ndarray]:
    """Independent samples of phi_{s,t}(x) and phi_{0,t-s}(x), shape (paths, points, 2)."""
    s, t = config.E1_KS_TIMES
    dt = 2.0**-config.E1_KS_DT_EXPONENT
    points = np.asarray(config.E1_KS_POINTS)
    samples = []
    for stream, (start, end) in enumerate(((s, t), (0.0, t - s))):
        seed = (config.SEED, 2, stream, replication)
        dw = brownian_increments(seed, config.E1_KS_PATHS, int(round(end / dt)), 2, dt)
        # phi_{s,t} uses the increments of [s, t] only; phi_{0,t-s} those of [0, t-s].
        samples.append(euler_endpoint(
            points, aggregation.DRIFT, aggregation.DIFFUSION, dw[int(round(start / dt)):], dt))
    return samples


def homogeneity_replications() -> dict[str, float]:
    """Frequency of p < 0.05 and median p-value over independent repetitions of the test.

    The noise is additive and state independent, so all states share one statistic per
    coordinate; the first state is used.
    """
    p_values = []
    for replication in range(config.E1_KS_REPLICATIONS):
        first, second = homogeneity_samples(replication)
        p_values += [ks_2samp(first[:, 0, j], second[:, 0, j]).pvalue for j in range(2)]
    p_values = np.asarray(p_values)
    return {"ks_replicated_tests": p_values.size,
            "ks_rejection_frequency_5pct": float((p_values < 0.05).mean()),
            "ks_median_p_value": float(np.median(p_values))}


def homogeneity_test() -> list[dict]:
    """Two-sample KS test of phi_{s,t}(x) against phi_{0,t-s}(x), independent paths."""
    s, t = config.E1_KS_TIMES
    samples = homogeneity_samples(0)
    rows = []
    for i, x in enumerate(config.E1_KS_POINTS):
        for j in range(2):
            test = ks_2samp(samples[0][:, i, j], samples[1][:, i, j])
            rows.append({"x": str(x), "coordinate": j + 1, "s": s, "t": t,
                         "n_per_sample": config.E1_KS_PATHS,
                         "ks_statistic": test.statistic, "p_value": test.pvalue,
                         "mean_st": samples[0][:, i, j].mean(),
                         "mean_0": samples[1][:, i, j].mean(),
                         "std_st": samples[0][:, i, j].std(), "std_0": samples[1][:, i, j].std()})
    return rows


def main(full: bool = False) -> None:
    """Run the mesh studies and the homogeneity test and save tables and figures.

    full: use E1_AGG_POINTS_FULL grid points per dimension in the multi-path study.
    """
    n_grid = config.E1_AGG_POINTS_FULL if full else config.E1_AGG_POINTS
    chunk = config.E1_CHUNK_FULL if full else config.E1_CHUNK
    started = time.time()
    rows = []
    for label, (points, weights) in populations(n_grid).items():
        rows += mesh_study(label, config.E1_PATHS, chunk, points, weights)
        print(f"{label}: {time.time() - started:.0f}s", flush=True)
    points, weights = populations(config.E1_GRID_POINTS)["continuous"]
    rows += mesh_study("continuous 40x40", config.E1_GRID_PATHS, config.E1_GRID_PATHS,
                       points, weights)
    table = save_table(rows, "exp1_identities")
    summary = save_table(orders(table), "exp1_orders")
    ks = save_table(homogeneity_test(), "exp1_homogeneity")
    selected = ["strong_error (off-mesh)", "flow (off-mesh)", "measure_cocycle (off-mesh)",
                "restart identity Eq.6 (off-mesh)", "Eq.7 ito_residual",
                "Eq.7 covariation_error", "Prop.2.9 semimartingale_residual",
                "Prop.2.9 diffusion_error", "Cor.2.10 restarted aggregate (off-mesh)"]
    plot_data = table[(table["population"] == "continuous") & table["quantity"].isin(selected)]
    mesh_plot(plot_data, "dt", "mean_over_paths", "quantity",
              "Experiment 1: mean residual vs Euler mesh (continuous population)",
              "exp1_convergence")
    on_mesh = table[table["quantity"].str.contains("on-mesh")
                    & ~table["quantity"].str.contains("strong_error")]
    save_metrics({
        "max_residual_on_mesh_identities": on_mesh["max_over_paths"].max(),
        "min_ks_p_value": ks["p_value"].min(),
        "max_ks_statistic": ks["ks_statistic"].max(),
        **homogeneity_replications(),
        "n_paths": config.E1_PATHS,
        "runtime_seconds": round(time.time() - started, 1),
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }, "exp1_metrics")
    print(summary.to_string())
    print(ks.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
