"""Writers of the aggregate metric tables and static figures in results/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def save_table(rows: list[dict] | pd.DataFrame, name: str) -> pd.DataFrame:
    """Write a summary table to results/<name>.csv and return it."""
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f"empty table {name}")
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.6g")
    return table


def save_metrics(metrics: dict, name: str) -> None:
    """Write scalar metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    text = json.dumps(metrics, indent=2, default=lambda v: np.asarray(v).item())
    (RESULTS_DIR / f"{name}.json").write_text(text + "\n")


def mesh_plot(table: pd.DataFrame, x: str, y: str, group: str, title: str, name: str,
              ylabel: str = "error") -> None:
    """Log-log plot of an error against the mesh, one line per value of ``group``."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, part in table.groupby(group, sort=False):
        part = part.sort_values(x)
        values = np.where(part[y] > 0, part[y], np.nan)
        if np.isfinite(values).any():
            ax.loglog(part[x], values, marker="o", label=str(label))
    ax.set_xlabel(f"mesh {x}")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, name)


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a static figure to results/<name>.png and close it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / f"{name}.png", dpi=130)
    plt.close(fig)
