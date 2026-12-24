# Guide for coding agents and contributors

Implements the numerical and empirical content of J. A. Londoño, "Short-horizon Duesenberry
equilibrium" (2026), arXiv:2603.16108v4. See `README.md` for the list of experiments.

## Layout

- `src/config.py` every experiment parameter as an UPPER_CASE module variable
- `src/flows.py`, `aggregation.py` flows, cocycles and aggregation (Section 2)
- `src/market.py`, `policy.py`, `rolling.py` market, optimal policy and rolling construction
- `src/population.py`, `equilibrium.py`, `conditional.py`, `parametrizations.py` equilibrium
  construction and Examples 5.1 and 5.3
- `src/empirical.py` equity-premium and risk-free-rate calculations
- `src/numerics.py`, `reporting.py` shared quadrature, estimators, tables and figures
- `data/data_loader.py` public macro-financial series; `data/generate_synthetic.py` Brownian
  increments and population grids
- `exp/` experiment scripts; `tests/` all pytest files; `results/` outputs and `RESULTS.md`

## Commands

```bash
python -m pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"
python -m exp.exp1_flow_aggregation
python -m exp.exp2_optimal_policy
python -m exp.exp3_rolling_limit
python -m exp.exp4_existence
python -m exp.exp5_premium_puzzles
python -m exp.exp6_labor_wealth
python -m exp.exp7_labor_income
```

Experiment 1 studies the continuous measure on an 8x8 grid of types on 1000 paths (and the 40x40
grid on 4 paths); `python -m exp.exp1_flow_aggregation --full` runs the 40x40 grid on all 1000
paths (about 2.4 hours). The other experiments have a single configuration.

## Conventions

- Parameters live only in `src/config.py`.
- Data is prepared only in `data/`; downloads are cached outside the repository and never
  committed. Only summary tables and static figures go to `results/`.
- API keys are read from the environment or an uncommitted `.env`.
- Every household type is driven by the same Brownian increments; coarse grids are sums of the
  fine increments, so mesh refinement compares the same paths.
- Unit tests use synthetic inputs; tests that need downloaded data are marked `market_data` and
  skipped without keys.
- A rerun overwrites the files in `results/`. The numbers and verdicts in `results/RESULTS.md`
  are written by hand: check them against the new files and update them.
