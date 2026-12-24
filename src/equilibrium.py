"""Short-horizon Duesenberry equilibrium: state price, market price and clearing checks.

Covers Theorem 4.6 (Eqs. 30-31, 35) and Examples 5.1 and 5.3. All three parametrizations
share one form: with chi_t(x) of finite variation and X_t = int y chi dmu,
L = -(eta/(-d eta)) I y chi, Q = y I u with u = chi - (eta/(-d eta)) d chi/dt, and
P = (eta I/(-d eta)) (1 - X).  Example 5.1 is chi = B / int y dmu, and a constant
endowment share Q = lambda I is X = lambda.
"""

import numpy as np

from src.numerics import cumulative_sum, cumulative_trapezoid, window_sums


def volatility_of_state_price(series: dict) -> tuple[np.ndarray, np.ndarray]:
    """Relative diffusions of I^mu and of -d eta/dt, each (time, path, n)."""
    return (series["diff_income"] / series["income"][..., None],
            series["diff_loading"] / series["loading"][..., None])


def coefficients(series: dict, share: np.ndarray, share_rate: np.ndarray) -> dict[str, np.ndarray]:
    """Equilibrium processes and exact Ito coefficients (time, path[, n]).

    share = X_t and share_rate = dX/dt. theta = Sigma^I/I - Sigma^gamma/loading
    (Eq. 48, written with d eta = -loading), H = loading/I (Eq. 30).
    """
    eta, loading, income = series["eta"], series["loading"], series["income"]
    sigma_income, sigma_loading = volatility_of_state_price(series)
    mu_income = series["drift_income"] / income
    mu_loading = series["drift_loading"] / loading
    H = loading / income
    theta = sigma_income - sigma_loading
    cross = np.sum(sigma_loading * sigma_income, axis=-1)
    r = -(mu_loading - mu_income + np.sum(sigma_income**2, axis=-1) - cross)
    price = eta * income * (1.0 - share) / loading
    b = (-loading / eta - share_rate / (1.0 - share) + mu_income - mu_loading
         + np.sum(sigma_loading**2, axis=-1) - cross)
    endowment = income * (share - eta * share_rate / loading)
    delta = (income - endowment) / price
    return {
        "H": H, "P": price, "L": -eta * income * share / loading, "Q": endowment,
        "r": r, "theta": theta, "b": b, "sigma": theta, "delta": delta,
        "no_arbitrage": b + delta - r - np.sum(theta * theta, axis=-1),
    }


def reconstruction_error(series_value: np.ndarray, drift: np.ndarray, diffusion: np.ndarray,
                         dw: np.ndarray, dt: float) -> np.ndarray:
    """Per-path sup |log X_t - log X_0 - int (mu - |s|^2/2) du - int s dW|.

    Confirms that (mu, s) are the Ito coefficients of the simulated process.
    """
    log_drift = drift - 0.5 * np.sum(diffusion**2, axis=-1)
    finite_variation = cumulative_sum(log_drift[:-1] * dt)
    martingale = cumulative_sum(np.sum(diffusion[:-1] * dw, axis=-1))
    change = np.log(series_value) - np.log(series_value[0])
    return np.abs(change - finite_variation - martingale).max(axis=0)


def realized_volatility(value: np.ndarray, dw: np.ndarray, window: int, dt: float) -> np.ndarray:
    """Windowed quadratic covariation <log X, W^k>/window, (windows, paths, n)."""
    increments = np.diff(np.log(value), axis=0)[..., None] * dw
    return window_sums(increments, window) / (window * dt)


def window_average(value: np.ndarray, window: int) -> np.ndarray:
    """Left-point average over consecutive windows of a (time, ...) series."""
    return window_sums(value[:-1], window) / window


def realized_drift(value: np.ndarray, window: int, dt: float) -> np.ndarray:
    """Windowed realized relative drift sum dX/X / window length."""
    return window_sums(np.diff(value, axis=0) / value[:-1], window) / (window * dt)


def hedging_portfolio(
    martingale: np.ndarray, H: np.ndarray, L: np.ndarray, theta: np.ndarray, sigma: np.ndarray,
    dw: np.ndarray, window: int, dt: float,
) -> np.ndarray:
    """Aggregate hedging portfolio backed out of M = H L - int H Q (Eq. 21).

    d<M, W>/dt = -H (varpi sigma + L theta), solved for the scalar varpi by least
    squares over the Brownian components at the left end of every window.
    """
    covariation = window_sums(np.diff(martingale, axis=0)[..., None] * dw, window) / (window * dt)
    starts = slice(0, -1, window)
    target = -covariation / H[starts][..., None] - (L[..., None] * theta)[starts]
    return np.sum(target * sigma[starts], axis=-1) / np.sum(sigma[starts] ** 2, axis=-1)


def discounted_endowment(H: np.ndarray, Q: np.ndarray, dt: float) -> np.ndarray:
    """int_0^t H_u Q_u du by the trapezoidal rule."""
    return cumulative_trapezoid(H * Q, dt)


def clearing_residuals(series: dict, eq: dict, dw: np.ndarray, window: int, dt: float,
                       martingale_diffusion: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-path residuals of the three clearing conditions of Definition 4.4.

    c^mu = -d eta/H against Q + D, xi = L + eta/H against P, and
    pi = eta kappa/H - varpi against P with kappa sigma = theta. "stock" takes varpi from
    the realized covariation of M = H L - int H Q; "stock_exact" from its Ito diffusion
    ``martingale_diffusion`` (time, path, n), zero when H L has finite variation.
    """
    H, price = eq["H"], eq["P"]
    consumption = series["loading"] / H
    dividends = price * eq["delta"]
    xi = eq["L"] + series["eta"] / H
    kappa = np.sum(eq["theta"] * eq["sigma"], axis=-1) / np.sum(eq["sigma"] ** 2, axis=-1)
    martingale = H * eq["L"] - discounted_endowment(H, eq["Q"], dt)
    varpi = hedging_portfolio(
        martingale, H, eq["L"], eq["theta"], eq["sigma"], dw, window, dt)
    starts = slice(0, -1, window)
    pi = (series["eta"] * kappa / H)[starts] - varpi
    if martingale_diffusion is None:
        martingale_diffusion = np.zeros_like(eq["sigma"])
    target = -martingale_diffusion / H[..., None] - eq["L"][..., None] * eq["theta"]
    varpi_exact = np.sum(target * eq["sigma"], axis=-1) / np.sum(eq["sigma"] ** 2, axis=-1)
    pi_exact = series["eta"] * kappa / H - varpi_exact
    return {
        "stock_exact": np.abs(pi_exact / price - 1.0).max(axis=0),
        "commodity": np.abs(consumption / (eq["Q"] + dividends) - 1.0).max(axis=0),
        "money": np.abs(xi / price - 1.0).max(axis=0),
        "stock": np.abs(pi / price[starts] - 1.0).max(axis=0),
        "stock_rmse": np.sqrt(np.mean((pi / price[starts] - 1.0) ** 2, axis=0)),
        "varpi_vs_minus_L": (np.abs(varpi + eq["L"][starts]) / price[starts]).max(axis=0),
    }


def volatility_checks(series: dict, eq: dict, dw: np.ndarray, window: int,
                      dt: float) -> dict[str, np.ndarray]:
    """Realized volatilities of P and H against the exact formula of Eq. (48)."""
    exact = window_average(eq["theta"], window)
    scale = np.linalg.norm(exact, axis=-1).mean()
    sigma_hat = realized_volatility(eq["P"], dw, window, dt)
    theta_hat = -realized_volatility(eq["H"], dw, window, dt)
    norm = lambda a: np.sqrt(np.mean(np.sum(a**2, axis=-1), axis=0))
    return {
        "sigma_rmse": norm(sigma_hat - exact) / scale,
        "theta_rmse": norm(theta_hat - exact) / scale,
        "sigma_minus_theta": norm(sigma_hat - theta_hat) / scale,
    }
