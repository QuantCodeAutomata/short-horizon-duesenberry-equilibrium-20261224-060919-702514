"""Experiment 6: labor-wealth primitive parametrization (Example 5.1, Remark 5.2).

Run: python -m exp.exp6_labor_wealth
"""

from src import parametrizations

CASES = (parametrizations.B_CASE, parametrizations.NO_LABOR)

if __name__ == "__main__":
    parametrizations.run_study(CASES, "exp6", "Experiment 6: Example 5.1 residuals vs Euler mesh")
