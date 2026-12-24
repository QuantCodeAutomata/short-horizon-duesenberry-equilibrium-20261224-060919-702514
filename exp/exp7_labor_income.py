"""Experiment 7: labor-income primitive parametrization (Example 5.3).

The chi primitive, the u primitive u = f + offset + eps t and the u primitive
u = 2 f eta/eta_0, which satisfies both inequalities (51) for all t.
Run: python -m exp.exp7_labor_income
"""

from src import parametrizations

CASES = (parametrizations.CHI_CASE, parametrizations.U_LINEAR, parametrizations.U_DECAYING)

if __name__ == "__main__":
    parametrizations.run_study(CASES, "exp7", "Experiment 7: Example 5.3 residuals vs Euler mesh")
