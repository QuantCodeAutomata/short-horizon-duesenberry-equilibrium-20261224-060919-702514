# Short-horizon Duesenberry equilibrium

Replication of the numerical and empirical content of:

> Jaime A. Londoño, "Short-horizon Duesenberry equilibrium" (2026), arXiv:2603.16108v4 [q-fin.MF].
> https://arxiv.org/abs/2603.16108

The paper builds a continuous-time equilibrium for a heterogeneous population whose household
types are transported by a Brownian flow. This repository checks its identities numerically on
simulated paths and reproduces its empirical calculations on public data. Findings, verdicts,
deviations and items not reproduced are in [`results/RESULTS.md`](results/RESULTS.md).

## Experiments

| Module | Content | Data | Runtime |
|---|---|---|---|
| `exp.exp1_flow_aggregation` | Brownian flow, cocycles, restart identity, aggregation (Section 2) | synthetic | 7 min |
| `exp.exp2_optimal_policy` | Optimal consumption and investment (Theorem 3.8, Corollary 3.9) | synthetic | 6 min |
| `exp.exp3_rolling_limit` | Rolling short-horizon construction and its limit (Theorem 4.2, Corollary 4.3) | synthetic | 1 min |
| `exp.exp4_existence` | Equilibrium construction and market clearing (Theorem 4.6, Definition 4.4) | synthetic | 6 min |
| `exp.exp5_premium_puzzles` | Equity premium and risk-free rate (Table 1, Remarks 4.8-4.9) | public data | < 1 min |
| `exp.exp6_labor_wealth` | Labor-wealth primitive (Example 5.1, Remark 5.2) | synthetic | 10 min |
| `exp.exp7_labor_income` | Labor-income primitive (Example 5.3) | synthetic | 11 min |

Runtimes are for 4 CPUs; no experiment needs more than 2 GB of memory.

## Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env   # fill in the keys
```

Experiment 5 needs `MASSIVE_API_KEY` (consumer price index). Its other series come from the
Jorda-Schularick-Taylor Macrohistory database, R. Shiller's data page, the Kenneth French data
library and FRED, none of which needs a key. Downloads are cached in the system temporary
directory. The other experiments need no data and no keys.

## Running

From the repository root:

```bash
python -m exp.exp1_flow_aggregation
python -m exp.exp2_optimal_policy
python -m exp.exp3_rolling_limit
python -m exp.exp4_existence
python -m exp.exp5_premium_puzzles
python -m exp.exp6_labor_wealth
python -m exp.exp7_labor_income
```

`python -m exp.exp1_flow_aggregation --full` runs the 1000-path study of Experiment 1 on the
40x40 grid of types instead of 8x8 (about 2.4 hours on one CPU).

`./reproduce.sh` installs the dependencies, runs the tests and then every experiment.
Each experiment writes its tables (`.csv`), metrics (`.json`) and figures (`.png`) to `results/`.

## Tests

```bash
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # without downloads or keys
```

Tests marked `market_data` download a data slice and are skipped when the API keys are not set.

## Layout

- `src/` models and algorithms; all experiment parameters are in `src/config.py`
- `exp/` one script per experiment
- `data/` data loading (`data_loader.py`) and synthetic inputs (`generate_synthetic.py`)
- `tests/` unit tests and reduced experiment workflows
- `results/` summary tables, figures and `RESULTS.md`
