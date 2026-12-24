"""Experiment 5: equity-premium and risk-free-rate decompositions (Table 1, Remarks 4.8-4.9).

Run: python -m exp.exp5_premium_puzzles
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config, empirical, reporting

ARITH, LOG = empirical.ARITHMETIC, empirical.LOG
# Data used for each Table 1 sample: (source, convention). Mehra uses the S&P series and
# arithmetic returns, Jorda et al. the JST database, Campbell log returns (Table 1 notes).
PRIMARY = {
    "Mehra 1889-2000": ("Shiller annual", ARITH),
    "Jorda et al. 1870-2015": ("JST annual", ARITH),
    "Jorda et al. 1963-2015": ("JST annual", ARITH),
    "Campbell 1891-1995": ("Shiller annual", LOG),
    "Campbell 1947-1996": ("CRSP quarterly", LOG),
    "Campbell 1970-1996": ("CRSP quarterly", LOG),
}
QUARTERLY_FIRST_YEAR = 1947  # first year with monthly CPI
METRICS = ("sigma_equity", "hat_ep", "ep", "theta")


def sample_returns(first: int, last: int, data: dict) -> dict[str, tuple[pd.DataFrame, int]]:
    """Real equity and bill returns of one sample from every source covering it."""
    result = {
        "JST annual": (empirical.annual_real_returns_jst(data["jst"], first, last), 1),
        "Shiller annual": (empirical.annual_real_returns_shiller(data["shiller"], first, last), 1),
    }
    if first >= QUARTERLY_FIRST_YEAR:
        quarterly = empirical.quarterly_real_returns(
            data["french"], data["tbill"], data["cpi"], first, last)
        result["CRSP quarterly"] = (quarterly, 4)
    return result


def table1_rows(data: dict) -> list[dict]:
    """Table 1 statistics for every sample, source and return convention."""
    rows = []
    for (label, first, last), paper in zip(config.E5_PERIODS, config.E5_TABLE1):
        reference = dict(zip(METRICS, paper))
        for source, (returns, periods) in sample_returns(first, last, data).items():
            for convention in (ARITH, LOG):
                stats = empirical.premium_statistics(
                    returns["equity"], returns["bill"], periods, convention)
                primary = PRIMARY[label] == (source, convention)
                row = {
                    "sample": label, "source": source, "convention": convention,
                    "primary": primary, "n_obs": len(returns),
                    "first_year": int(str(returns.index[0])[:4]),
                    "last_year": int(str(returns.index[-1])[:4]),
                    **stats, **empirical.table1_check(stats),
                    **{f"paper_{name}": reference[name] for name in METRICS},
                }
                if primary:
                    for name in METRICS:
                        row[f"verdict_{name}"] = empirical.verdict_value(stats[name], reference[name])
                    row.update(empirical.bootstrap_intervals(
                        returns, periods, convention, config.E5_BOOTSTRAP_REPS, config.SEED))
                    values = returns["equity"].to_numpy()
                    row["garch_sigma_equity"] = empirical.garch_unconditional_volatility(
                        np.log1p(values) if convention == LOG else values, periods)
                rows.append(row)
    return rows


def window(series: pd.Series, first: int, last: int) -> pd.Series:
    """Observations of a date-indexed series within calendar years first..last."""
    years = series.index.year
    return series[(years >= first) & (years <= last)]


def consumption_rows(data: dict) -> list[dict]:
    """Post-war drift b^c and volatility sigma^c of consumption from several series."""
    first, last = config.E5_RATE_SAMPLE
    rows = []
    for series_id, label, periods in config.E5_CONSUMPTION_SERIES:
        level = data_loader.load_fred(series_id)
        population = data_loader.load_fred(config.E5_POPULATION_SERIES)
        for per_capita in (False, True):
            values = (level / population).dropna() if per_capita else level
            moments = empirical.consumption_moments(window(values, first, last), periods)
            rows.append({"series": f"{label}{' per capita' if per_capita else ''} (quarterly)",
                         "real": "real" in label, **moments})
    annual = {
        "JST real consumption per capita (annual)": data["jst"]["rconsbarro"],
        "Shiller real consumption per capita (annual)": data["shiller"]["consumption"],
    }
    for label, level in annual.items():
        level = level.loc[first - 1:last].dropna()
        rows.append({"series": label, "real": True,
                     **empirical.consumption_moments(level, 1),
                     "last_year": int(level.index[-1])})
    return rows


def observed_rates(data: dict) -> dict[str, float]:
    """Mean nominal and real 3-month bill rate over the Remark 4.9 window."""
    first, last = config.E5_RATE_SAMPLE
    nominal = window(data["tbill"], first, last).mean() / 100.0
    quarterly = empirical.quarterly_real_returns(
        data["french"], data["tbill"], data["cpi"], first, last)
    inflation = window(data["cpi"], first - 1, last).resample("YS").mean().pct_change().dropna()
    return {"nominal": nominal, "real": quarterly["bill"].mean() * 4,
            "inflation": window(inflation, first, last).mean()}


def rate_rows(consumption: list[dict], observed: dict[str, float]) -> list[dict]:
    """Risk-free rates of Remark 4.9 with the paper's inputs and with estimated inputs."""
    gamma, sigma = config.E5_IMPATIENCE, config.E5_CONSUMPTION_VOL
    nominal_b, real_b = config.E5_NOMINAL_CONSUMPTION_GROWTH, config.E5_REAL_CONSUMPTION_GROWTH
    paper = config.E5_PAPER_RATES
    computed = [
        ("constant impatience, nominal", "const_nominal",
         empirical.constant_impatience_rate(nominal_b, gamma, sigma)),
        ("constant impatience, real", "const_real",
         empirical.constant_impatience_rate(real_b, gamma, sigma)),
        ("heterogeneous impatience (46), nominal", "het_nominal",
         empirical.heterogeneous_rate(nominal_b, gamma, config.E5_CONSUMPTION_PREMIUM)),
        ("heterogeneous impatience (46), real (b^c rounded to 2%)", "het_real",
         empirical.heterogeneous_rate(config.E5_REAL_DRIFT, gamma,
                                      config.E5_REAL_CONSUMPTION_PREMIUM)),
        ("observed nominal 3-month bill rate", "observed_nominal", observed["nominal"]),
    ]
    rows = [{"quantity": name, "inputs": "data" if key == "observed_nominal" else "paper",
             "rate": value, "paper": paper[key],
             "verdict": empirical.verdict_value(value, paper[key])}
            for name, key, value in computed]
    low, high = config.E5_OBSERVED_REAL_RANGE
    rows.append({"quantity": "observed real 3-month bill rate", "inputs": "data",
                 "rate": observed["real"], "paper": f"{low}-{high}",
                 "verdict": ("reproduced" if low <= observed["real"] <= high
                             else "not reproduced")})
    rows.append({"quantity": "heterogeneous impatience (46), real with b^c = 2.31%",
                 "inputs": "paper", "rate": empirical.heterogeneous_rate(
                     real_b, gamma, config.E5_REAL_CONSUMPTION_PREMIUM)})
    estimated = {row["series"]: row for row in consumption}
    for series, nominal in (("nominal total PCE (quarterly)", True),
                            ("real total PCE (quarterly)", False),
                            ("nominal total PCE per capita (quarterly)", True),
                            ("real total PCE per capita (quarterly)", False)):
        drift, vol = estimated[series]["b_c"], estimated[series]["sigma_c"]
        premium = config.E5_CONSUMPTION_PREMIUM if nominal else config.E5_REAL_CONSUMPTION_PREMIUM
        rows.append({"quantity": f"constant impatience, {series}", "inputs": "estimated b^c, sigma^c",
                     "rate": empirical.constant_impatience_rate(drift, gamma, vol)})
        rows.append({"quantity": f"heterogeneous impatience (46), {series}",
                     "inputs": "estimated b^c, paper premium",
                     "rate": empirical.heterogeneous_rate(drift, gamma, premium)})
    rows.append({"quantity": "precautionary term, homogeneous population ||sigma^c||^2",
                 "inputs": "paper", "rate": sigma**2, "paper": 0.0002,
                 # near zero: compared at the rounding of the paper's value
                 "verdict": ("reproduced" if round(sigma**2, 4) == 0.0002 else "not reproduced")})
    rows.append({"quantity": "amplification of precautionary term (premium / ||sigma^c||^2)",
                 "inputs": "paper", "rate": config.E5_CONSUMPTION_PREMIUM / sigma**2})
    return rows


def implication_rows(table: pd.DataFrame, estimated_sigma: float) -> tuple[list, list, list]:
    """Implied impatience volatility, labor-wealth volatility and Eq. (45) sensitivity."""
    impatience, labor, ratios = [], [], []
    for row in table[table["primary"]].to_dict("records"):
        for origin, sigma_c in (("paper", config.E5_CONSUMPTION_VOL), ("estimated", estimated_sigma)):
            implied = empirical.implied_impatience_volatility(sigma_c, row["theta"])
            impatience.append({"sample": row["sample"], "sigma_c_source": origin,
                               "sigma_c": sigma_c, "theta": row["theta"], **implied})
        for correlation in config.E5_CORRELATIONS:
            volatility = empirical.required_labor_volatility(
                row["theta"], row["sigma_equity"], config.E5_LABOR_SHARE, correlation)
            labor.append({"sample": row["sample"], "correlation": correlation,
                          "target_sigma_w": row["theta"], "sigma_equity": row["sigma_equity"],
                          "required_sigma_labor": volatility})
        for ratio in config.E5_VOL_RATIOS:
            predicted = ratio * row["sigma_equity"] ** 2
            ratios.append({"sample": row["sample"], "sigma_w_over_sigma": ratio,
                           "predicted_ep": predicted, "observed_ep": row["ep"],
                           "predicted_over_observed": predicted / row["ep"]})
    return impatience, labor, ratios


def borrowing_rows(tbill: pd.Series, labor: list[dict]) -> list[dict]:
    """Volatility of household borrowing rates against the bill rate (Remark 4.9).

    The implied duration D solves sigma_labor = D * (rate volatility), the first-order
    price sensitivity of a claim on labor income; the paper specifies no valuation model.
    """
    required = [row["required_sigma_labor"] for row in labor]
    rows = []
    for series in config.E5_BORROWING_SERIES:
        rate = data_loader.load_fred(series)
        stats = empirical.rate_volatility(rate)
        same_period = empirical.rate_volatility(tbill.loc[rate.dropna().index[0]:rate.dropna().index[-1]])
        rows.append({"series": series, **stats,
                     "bill_mean_rate": same_period["mean_rate"],
                     "bill_vol_change": same_period["vol_change"],
                     "required_duration_min": min(required) / stats["vol_change"],
                     "required_duration_max": max(required) / stats["vol_change"]})
    return rows


def plot_table1(table: pd.DataFrame) -> None:
    """Observed premium, proxy prediction and paper values per sample."""
    primary = table[table["primary"]]
    x = np.arange(len(primary))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, name, title in ((axes[0], "ep", "Equity premium EP"),
                            (axes[1], "theta", "Implied market price of risk")):
        ax.bar(x - 0.2, primary[name], 0.4, label=f"computed {name}")
        ax.bar(x + 0.2, primary[f"paper_{name}"], 0.4, label=f"paper {name}")
        comparison = "hat_ep" if name == "ep" else "sigma_equity"
        ax.plot(x, primary[comparison], "ko", label=f"computed {comparison}")
        ax.set_xticks(x, primary["sample"], rotation=35, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("annual rate" if name == "ep" else "ratio")
        ax.legend(fontsize=8)
    fig.tight_layout()
    reporting.save_figure(fig, "exp5_table1")


def main() -> None:
    """Run the empirical evaluation and write its tables."""
    data = {"jst": data_loader.load_jst_us(), "shiller": data_loader.load_shiller_annual(),
            "french": data_loader.load_french_monthly(),
            "tbill": data_loader.load_fred("TB3MS"), "cpi": data_loader.load_massive_cpi()}
    table = reporting.save_table(table1_rows(data), "exp5_table1")
    consumption = consumption_rows(data)
    reporting.save_table(consumption, "exp5_consumption")
    observed = observed_rates(data)
    reporting.save_table(rate_rows(consumption, observed), "exp5_rates")
    estimated_sigma = next(row["sigma_c"] for row in consumption
                           if row["series"] == "real total PCE (quarterly)")
    impatience, labor, ratios = implication_rows(table, estimated_sigma)
    reporting.save_table(impatience, "exp5_impatience_volatility")
    reporting.save_table(labor, "exp5_labor_volatility")
    reporting.save_table(ratios, "exp5_volatility_sensitivity")
    reporting.save_table(borrowing_rows(data["tbill"], labor), "exp5_borrowing_rates")
    plot_table1(table)
    primary = table[table["primary"]]
    reporting.save_metrics({
        "all_ep_exceed_hat_ep": bool(primary["ep_exceeds_hat_ep"].all()),
        "n_theta_in_range": int(primary["theta_in_range"].sum()),
        "theta_min": primary["theta"].min(), "theta_max": primary["theta"].max(),
        "observed_nominal_rate": observed["nominal"], "observed_real_rate": observed["real"],
        "mean_inflation": observed["inflation"],
    }, "exp5_metrics")
    print(primary[["sample", "first_year", "last_year", "n_obs", *METRICS]].to_string(index=False))


if __name__ == "__main__":
    main()
