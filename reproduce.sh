#!/usr/bin/env bash
# Install the dependencies, run the tests and all experiments (about 45 minutes on 4 CPUs).
# Experiment 5 downloads public data and needs MASSIVE_API_KEY (environment or .env).
set -euo pipefail
cd "$(dirname "$0")"

python -m pip install -r requirements.txt
python -m pytest
python -m exp.exp1_flow_aggregation
python -m exp.exp2_optimal_policy
python -m exp.exp3_rolling_limit
python -m exp.exp4_existence
python -m exp.exp5_premium_puzzles
python -m exp.exp6_labor_wealth
python -m exp.exp7_labor_income
