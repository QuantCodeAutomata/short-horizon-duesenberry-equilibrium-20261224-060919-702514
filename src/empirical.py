"""Equity-premium and risk-free-rate decompositions (Corollary 4.7, Remarks 4.8-4.9)."""

import numpy as np
import pandas as pd
from arch import arch_model
from arch.bootstrap import IIDBootstrap

from src import config

ARITHMETIC = "arithmetic"
LOG = "log"


def annual_real_returns_jst(jst: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Real gross-of-inflation equity and bill returns from JST for years first..last."""
    inflation = jst["cpi"] / jst["cpi"].shift(1) - 1.0
    frame = pd.DataFrame({
        "equity": (1.0 + jst["eq_tr"]) / (1.0 + inflation) - 1.0,
        "bill": (1.0 + jst["bill_rate"]) / (1.0 + inflation) - 1.0,
    })
    return frame.loc[first:last].dropna()


def annual_real_returns_shiller(shiller: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Real S&P Composite and one-year interest returns of years first..last."""
    frame = shiller[["real_stock_return", "real_bill_return"]]
    frame = frame.rename(columns={"real_stock_return": "equity", "real_bill_return": "bill"})
    return frame.loc[first:last].dropna()


def quarterly_real_returns(french: pd.DataFrame, tbill: pd.Series, cpi: pd.Series,
                           first: int, last: int) -> pd.DataFrame:
    """Quarterly real CRSP value-weighted market and 3-month bill returns.

    The bill return of quarter q is the TB3MS yield of its first month held for one
    quarter; returns are deflated by the CPI change between quarter-end months.
    """
    market = (1.0 + french["market"]).groupby(french.index.asfreq("Q")).prod(min_count=3) - 1.0
    monthly_cpi = cpi.copy()
    monthly_cpi.index = monthly_cpi.index.to_period("M")
    quarter_cpi = monthly_cpi[monthly_cpi.index.month % 3 == 0]
    quarter_cpi.index = quarter_cpi.index.asfreq("Q")
    inflation = quarter_cpi / quarter_cpi.shift(1) - 1.0
    yields = tbill.copy()
    yields.index = yields.index.to_period("M")
    first_month = yields[yields.index.month % 3 == 1]
    first_month.index = first_month.index.asfreq("Q")
    bill = (1.0 + first_month / 100.0) ** 0.25 - 1.0
    frame = pd.DataFrame({
        "equity": (1.0 + market) / (1.0 + inflation) - 1.0,
        "bill": (1.0 + bill) / (1.0 + inflation) - 1.0,
    }).dropna()
    years = frame.index.year
    return frame[(years >= first) & (years <= last)]


def premium_statistics(equity: np.ndarray, bill: np.ndarray, periods_per_year: int,
                       convention: str) -> dict[str, float]:
    """sigma^Sigma, HatEP = (sigma^Sigma)^2, EP and vartheta = EP/sigma^Sigma, annualized.

    ``arithmetic``: moments of simple returns. ``log``: moments of log returns, the
    convention of Campbell (1999, Table 2) named in the notes of Table 1.
    """
    equity, bill = np.asarray(equity, float), np.asarray(bill, float)
    if equity.size < 2 or equity.shape != bill.shape:
        raise ValueError("need at least two paired observations")
    if convention == LOG:
        log_equity, log_bill = np.log1p(equity), np.log1p(bill)
        sigma = log_equity.std(ddof=1) * np.sqrt(periods_per_year)
        premium = (log_equity - log_bill).mean() * periods_per_year
    elif convention == ARITHMETIC:
        sigma = equity.std(ddof=1) * np.sqrt(periods_per_year)
        premium = (equity - bill).mean() * periods_per_year
    else:
        raise ValueError(f"unknown convention {convention}")
    return {"sigma_equity": sigma, "hat_ep": sigma**2, "ep": premium, "theta": premium / sigma}


def bootstrap_intervals(returns: pd.DataFrame, periods_per_year: int, convention: str,
                        reps: int, seed: int) -> dict[str, float]:
    """95% iid-bootstrap percentile intervals of sigma, EP and vartheta (arch IIDBootstrap)."""
    def statistics(equity: np.ndarray, bill: np.ndarray) -> np.ndarray:
        result = premium_statistics(equity, bill, periods_per_year, convention)
        return np.array([result["sigma_equity"], result["ep"], result["theta"]])

    bootstrap = IIDBootstrap(returns["equity"].to_numpy(), returns["bill"].to_numpy(), seed=seed)
    bounds = bootstrap.conf_int(statistics, reps=reps, method="percentile", size=0.95)
    names = ("sigma_equity", "ep", "theta")
    return {f"{name}_{side}": bounds[row, i]
            for i, name in enumerate(names) for row, side in enumerate(("lo", "hi"))}


def garch_unconditional_volatility(returns: np.ndarray, periods_per_year: int) -> float:
    """Annualized GARCH(1,1) unconditional volatility; NaN when the fit is not stationary."""
    fit = arch_model(100.0 * np.asarray(returns), mean="Constant", vol="GARCH",
                     p=1, q=1, rescale=False).fit(disp="off")
    persistence = fit.params["alpha[1]"] + fit.params["beta[1]"]
    if persistence >= 0.999:
        return float("nan")
    return float(np.sqrt(fit.params["omega"] / (1.0 - persistence) * periods_per_year) / 100.0)


def consumption_moments(level: pd.Series, periods_per_year: int) -> dict[str, float]:
    """Annualized drift b^c and volatility ||sigma^c|| of a consumption level series.

    b^c is the drift of dc/c, i.e. the mean log growth plus half the variance.
    """
    growth = np.log(level).diff().dropna()
    sigma = growth.std(ddof=1) * np.sqrt(periods_per_year)
    return {"b_c": growth.mean() * periods_per_year + 0.5 * sigma**2, "sigma_c": sigma,
            "n_obs": int(growth.size)}


def constant_impatience_rate(drift: float, impatience: float, consumption_vol: float) -> float:
    """r = b^c + gamma - ||sigma^c||^2 (homogeneous constant impatience, Remark 4.9)."""
    return drift + impatience - consumption_vol**2


def heterogeneous_rate(drift: float, impatience: float, premium: float) -> float:
    """Eq. (46) at leading order, b^{-d eta} = -gamma: r = b^c + gamma - (sigma^c)^T theta."""
    return drift + impatience - premium


def implied_impatience_volatility(consumption_vol: float, theta: float) -> dict[str, float]:
    """sigma^{-d eta} = sigma^c - theta (Remark 4.8) for one Brownian factor."""
    implied = consumption_vol - theta
    return {"sigma_minus_d_eta": implied, "covariation_c_d_eta": consumption_vol * implied}


def required_labor_volatility(target: float, equity_vol: float, labor_share: float,
                              correlation: float) -> float:
    """Labor-wealth volatility giving total-wealth volatility ``target``.

    Solves (s sigma_L)^2 + 2 rho s (1-s) sigma_L sigma_E + ((1-s) sigma_E)^2 = target^2
    for the nonnegative root sigma_L; NaN when no nonnegative root exists.
    """
    equity_part = (1.0 - labor_share) * equity_vol
    discriminant = target**2 - (1.0 - correlation**2) * equity_part**2
    if discriminant < 0:
        return float("nan")
    root = -correlation * equity_part + np.sqrt(discriminant)
    return float(root / labor_share) if root >= 0 else float("nan")


def rate_volatility(rate: pd.Series) -> dict[str, float]:
    """Annualized volatility of quarterly changes and log changes of a lending rate (%)."""
    quarterly = rate.resample("QS").last().dropna()
    return {
        "mean_rate": quarterly.mean() / 100.0,
        "vol_change": quarterly.diff().std(ddof=1) * 2.0 / 100.0,
        "vol_log_change": np.log(quarterly).diff().std(ddof=1) * 2.0,
        "n_quarters": int(quarterly.size),
    }


def verdict_value(computed: float, paper: float) -> str:
    """Verdict of one metric: within 10% same sign / material (>50% or sign) / partial."""
    if np.sign(computed) != np.sign(paper) or abs(computed - paper) > 0.5 * abs(paper):
        return "not reproduced"
    if abs(computed - paper) <= 0.1 * abs(paper):
        return "reproduced"
    return "partially reproduced"


def table1_check(stats: dict[str, float]) -> dict[str, bool]:
    """EP > HatEP (equivalently theta > sigma) and theta in the stated range."""
    low, high = config.E5_THETA_RANGE
    return {"ep_exceeds_hat_ep": bool(stats["ep"] > stats["hat_ep"]),
            "theta_in_range": bool(low <= round(stats["theta"], 2) <= high)}
