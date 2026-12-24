"""Experiment 3: short-horizon rolling construction and its vanishing-mesh limit.

Definition 4.1 recursions against the processes of Theorem 4.2, the financing
identity (13), admissibility, state-tameness and the aggregate identities of
Corollary 4.3. Run: python -m exp.exp3_rolling_limit
"""

import resource
import time

import numpy as np

from data.generate_synthetic import brownian_increments, discrete_population
from src import config, rolling
from src.market import (ENDOWMENT_KINDS, endowment, financing_residual, smooth_market_kappa,
                        state_price)
from src.numerics import convergence_order, cumulative_sum
from src.reporting import mesh_plot, save_metrics, save_table

TYPES, MASS = discrete_population(config.TYPES, config.TYPE_WEIGHTS)
TYPES = TYPES.ravel()
Y = np.asarray(config.TYPE_WEALTH)
Q_LEVEL = np.asarray(config.TYPE_ENDOWMENT)
HORIZON = config.E3_HORIZON


def convergence_study() -> tuple[list[dict], list[dict], list[dict]]:
    """Mesh errors, admissibility/tameness bounds and aggregate residuals."""
    steps = int(round(HORIZON * 2**config.E3_REF_DT_EXPONENT))
    thin = 2 ** (config.E3_REF_DT_EXPONENT - config.E3_EVAL_DT_EXPONENT)
    errors: dict[int, dict[str, list]] = {k: {} for k in config.E3_MESH_EXPONENTS}
    aggregates: dict[str, list] = {}
    bounds = {"min_xi_minus_L": np.inf, "min_H_xi_bond": np.inf, "min_H_xi_state_price": np.inf,
              "max_quadrature_gap": 0.0}
    for start in range(0, config.E3_PATHS, config.E3_CHUNK):
        size = min(config.E3_CHUNK, config.E3_PATHS - start)
        dw = brownian_increments((config.SEED, 30, start), size, steps, 1, HORIZON / steps)
        w_ref = cumulative_sum(dw[..., 0])
        t_ref = np.linspace(0.0, HORIZON, steps + 1)
        evaluated = rolling.limit_processes(t_ref[::thin], w_ref[::thin], TYPES, Y)
        # Impatience integral on the reference mesh, then restricted to the comparison grid.
        for offset in range(0, size, 25):
            part = slice(offset, offset + 25)
            fine = rolling.limit_processes(t_ref, w_ref[:, part], TYPES, Y)
            account = fine["account"][::thin]
            bounds["max_quadrature_gap"] = max(
                bounds["max_quadrature_gap"],
                np.abs(evaluated["account"][:, part] / account - 1.0).max())
            for key in ("integral", "account", "consumption"):
                evaluated[key][:, part] = fine[key][::thin]
        t = t_ref[::thin]
        for k in config.E3_MESH_EXPONENTS:
            stride = 2 ** (config.E3_EVAL_DT_EXPONENT - k)
            for name, value in rolling.convergence_errors(t, evaluated, Y, stride).items():
                errors[k].setdefault(name, []).append(value)
        for name, value in rolling.aggregate_identities(t, evaluated, MASS, Y).items():
            aggregates.setdefault(name, []).append(value)
        H = evaluated["H"][:, :, None]
        bounds["min_xi_minus_L"] = min(bounds["min_xi_minus_L"], evaluated["account"].min())
        for kind in ENDOWMENT_KINDS:
            _, L, _ = endowment(kind, t[:, None, None], H, Q_LEVEL)
            value = (H * (L + evaluated["account"])).min()
            bounds[f"min_H_xi_{kind}"] = min(bounds[f"min_H_xi_{kind}"], value)
    rows = []
    for k, values in errors.items():
        for name, parts in values.items():
            paths = np.concatenate(parts)
            rows.append({"quantity": name, "mesh": 2.0**-k, "n_paths": paths.size,
                         "mean_over_paths": paths.mean(), "max_over_paths": paths.max()})
    order_rows = []
    for name in errors[config.E3_MESH_EXPONENTS[0]]:
        part = [r for r in rows if r["quantity"] == name]
        mesh = np.array([r["mesh"] for r in part])
        mean = np.array([r["mean_over_paths"] for r in part])
        order_rows.append({"quantity": name, "order": convergence_order(mesh, mean),
                           "error_coarsest": mean[0], "error_finest": mean[-1],
                           "max_finest": part[-1]["max_over_paths"]})
    identity_rows = [{"quantity": name, "mean_over_paths": np.concatenate(parts).mean(),
                      "max_over_paths": np.concatenate(parts).max()}
                     for name, parts in aggregates.items()]
    bound_rows = [{"quantity": name, "value": value} for name, value in bounds.items()]
    return rows, order_rows, identity_rows + [
        {"quantity": r["quantity"], "mean_over_paths": r["value"], "max_over_paths": r["value"]}
        for r in bound_rows]


def financing_study() -> list[dict]:
    """Monte Carlo verification of identity (13) for the limit triple (xi, c, Q)."""
    kappa = smooth_market_kappa()
    finest = max(config.E3_FINANCE_DT_EXPONENTS)
    chunk = config.E3_CHUNK
    stats: dict[tuple, list] = {}
    for start in range(0, config.E3_FINANCE_PATHS, chunk):
        size = min(chunk, config.E3_FINANCE_PATHS - start)
        steps = int(round(HORIZON * 2**finest))
        fine = brownian_increments((config.SEED, 31, start), size, steps, 1, HORIZON / steps)
        for k in config.E3_FINANCE_DT_EXPONENTS:
            dw = fine.reshape(-1, 2 ** (finest - k), size, 1).sum(axis=1)[..., 0]
            t = np.linspace(0.0, HORIZON, dw.shape[0] + 1)
            w = cumulative_sum(dw)
            limit = rolling.limit_processes(t, w, TYPES, Y)
            H, tt = limit["H"][:, :, None], t[:, None, None]
            for kind in ENDOWMENT_KINDS:
                Q, L, varpi = endowment(kind, tt, H, Q_LEVEL)
                xi = L + limit["account"]
                pi = limit["account"] * kappa - varpi
                residual = financing_residual(
                    tt, dw[:, :, None], xi, limit["consumption"], Q, pi)
                entry = stats.setdefault((kind, k), [[], []])
                entry[0].append(np.abs(residual).max(axis=(0, 2)))
                entry[1].append(residual[-1].copy())
    rows = []
    for (kind, k), (sup, terminal) in stats.items():
        sup, terminal = np.concatenate(sup), np.concatenate(terminal)
        rows.append({
            "endowment": kind, "dt": 2.0**-k, "n_paths": sup.size,
            "mean_sup_residual": sup.mean(), "max_sup_residual": sup.max(),
            "mean_terminal_residual": terminal.mean(axis=0) @ MASS,
            "se_terminal_residual": (terminal @ MASS).std() / np.sqrt(sup.size),
        })
    return rows


def main() -> None:
    """Run the convergence, financing and aggregate checks and save the results."""
    started = time.time()
    rows, order_rows, identity_rows = convergence_study()
    print(f"convergence done {time.time() - started:.0f}s", flush=True)
    table = save_table(rows, "exp3_convergence")
    orders = save_table(order_rows, "exp3_orders")
    identities = save_table(identity_rows, "exp3_aggregates")
    financing = save_table(financing_study(), "exp3_financing")
    mesh_plot(table[table["quantity"] != "consumption_rel"], "mesh", "mean_over_paths",
              "quantity", "Experiment 3: rolling construction error vs partition mesh",
              "exp3_convergence")
    metrics = {f"order_{r['quantity']}": r["order"] for _, r in orders.iterrows()}
    metrics.update({f"finest_{r['quantity']}": r["error_finest"] for _, r in orders.iterrows()})
    metrics.update({r["quantity"]: r["max_over_paths"] for _, r in identities.iterrows()})
    for kind, part in financing.groupby("endowment"):
        metrics[f"financing_order_{kind}"] = convergence_order(
            part["dt"].to_numpy(), part["mean_sup_residual"].to_numpy())
    metrics["runtime_seconds"] = round(time.time() - started, 1)
    metrics["peak_memory_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    save_metrics(metrics, "exp3_metrics")
    print(orders.to_string())
    print(identities.to_string())
    print(financing.to_string())


if __name__ == "__main__":
    main()
