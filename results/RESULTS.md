# Short-horizon Duesenberry equilibrium — replication results

J. A. Londoño, "Short-horizon Duesenberry equilibrium" (2026), arXiv:2603.16108v4.

Verdicts: *reproduced* = within 10% of the paper's value with the same sign, or the stated identity or property holds (to rounding, or with a residual that vanishes as the mesh is refined); *not reproduced* = opposite sign, more than 50% away, or the property fails; otherwise *partially reproduced*. Experiments 1-4, 6 and 7 are theoretical: the paper gives no numbers, so the targets are its identities. All parameters are in `src/config.py`.

## Experiment 1: Brownian-flow population dynamics, cocycles and pathwise aggregation

1000 paths per mesh; files `exp1_*`.

| Property | Result | Verdict |
|---|---|---|
| Flow property, Eqs. (3)-(6), Cor. 2.10 on-mesh | max residual 2.2e-15 | reproduced |
| Off-mesh flow and weight cocycle, discrete measure | orders 0.99, 0.99 | reproduced |
| Off-mesh kernel and measure cocycles (indicator sets) | mean-error orders 0.74, 0.53 | reproduced (in mean) |
| Restart identity (6), off-mesh, discrete measure | order 1.00 | reproduced |
| Aggregation formula (7), discrete measure | residual order 0.58 | reproduced |
| Proposition 2.9, continuous measure | residual order 0.98, drift error 1.00, diffusion error 0.50 | reproduced |
| Temporal homogeneity (two-sample KS) | 100 repetitions: rejection frequency 0.06 at 5%, median p 0.53 | reproduced |

Indicator functions are discontinuous, so single paths near a set boundary keep an off-mesh error of order one; only the frequency of such paths falls with the mesh.

## Experiment 2: optimal consumption and investment (Theorem 3.8, Corollary 3.9)

| Property | Result (finest mesh) | Verdict |
|---|---|---|
| Financing identity (13) | max residual 0.015 (bond), 0.050 (state-price endowment), order 0.48 | reproduced |
| Deflated identity (15) | max residual 0.044 (bond, order 0.48), 3.9e-10 (state-price) | reproduced |
| Budget identity (22) | max residual 4.0e-10; martingale integrand below 1e-15 | reproduced |
| Admissibility xi >= L | min xi - L = 0.12 > 0 | reproduced |
| State-tameness, bond-financed endowment | H L has no uniform lower bound | not reproduced |
| State-tameness, state-price endowment | H L >= -16 | reproduced |
| Optimality (18) | 156 of 156 alternative cases have a positive utility gap (smallest 0.00034, 6.6 standard errors) | reproduced |
| Candidate value against dual bound | max relative difference 1.7e-7 | reproduced |
| Budget inequality (23) | candidate error 1.1e-16; largest alternative estimate 1.0020 with y = 1, excess at most 1.6 standard errors | reproduced |
| Corollary 3.9 aggregates | max residual 4.4e-15 (xi, c); at most 1.4e-14 (pi) | reproduced |

## Experiment 3: short-horizon rolling construction and its vanishing-mesh limit

| Property | Result | Verdict |
|---|---|---|
| xi and pi converge to Theorem 4.2 | orders 0.98, 0.98 | reproduced |
| c converges, at partition nodes | order 0.96 | reproduced |
| c converges, supremum over all times at rate O(mesh) | order 0.43 (finest error 0.050) | not reproduced (rate) |
| Financing identity (13) for the limit, 10000 paths | orders 0.49 (both endowments) | reproduced |
| Loading: analytic integral against H c | max difference 6.7e-16 | reproduced |
| Loading: numerical time derivative | max difference 0.010 | reproduced |
| Wealth and portfolio aggregates (Cor. 4.3) | max residual 5.6e-16 | reproduced |
| State-tameness, bond-financed endowment | H L has no uniform lower bound | not reproduced |

## Experiment 4: construction of a short-horizon equilibrium (Theorem 4.6, Definition 4.4)

Two endowment shares Q/I: constant and state-dependent; 10000 paths; files `exp4_*`.

| Property | Constant share | State-dependent share | Verdict |
|---|---|---|---|
| H_0 = 1 | 2.2e-16 | 2.2e-16 | reproduced |
| b + delta - r = sigma theta | 2.0e-16 | 1.5e-6 | reproduced |
| Commodity and money clearing | 8.9e-16 | 8.9e-16 | reproduced |
| Stock clearing, exact hedge | 1.3e-15 | 7.8e-16 | reproduced |
| Stock clearing, hedge estimated from covariation | 1.8e-8 (order 2.09) | 0.19 (order 0.54) | reproduced |
| P > 0 (minimum) | 1.70 | 0.77 | reproduced |
| eta non-increasing (largest increment) | -2.2e-4 | -2.2e-4 | reproduced |
| Bound (38): E int H Q <= eta_0 = 4.878 | 2.927 | 3.271 | reproduced |

## Experiment 5: equity-premium and risk-free-rate decompositions (Table 1, Remarks 4.8-4.9)

### Table 1 (computed / paper)

| Sample (series, returns) | sigma | sigma^2 | EP | theta | Verdict |
|---|---|---|---|---|---|
| Mehra 1889-2000 (Shiller, arithmetic) | 0.182 / 0.186 | 0.033 / 0.035 | 0.0625 / 0.069 | 0.344 / 0.37 | reproduced |
| Jorda et al. 1870-2015 (JST, arithmetic) | 0.185 / 0.192 | 0.034 / 0.037 | 0.0622 / 0.0694 | 0.336 / 0.36 | EP partially reproduced, others reproduced |
| Jorda et al. 1963-2015 (JST, arithmetic) | 0.163 / 0.163 | 0.027 / 0.027 | 0.0569 / 0.0569 | 0.349 / 0.35 | reproduced |
| Campbell 1891-1995 (Shiller, log) | 0.176 / 0.186 | 0.031 / 0.035 | 0.0451 / 0.0474 | 0.256 / 0.25 | sigma^2 partially reproduced, others reproduced |
| Campbell 1947-1996 (CRSP quarterly, log) | 0.158 / 0.155 | 0.025 / 0.024 | 0.0689 / 0.0678 | 0.435 / 0.44 | reproduced |
| Campbell 1970-1996 (CRSP quarterly, log) | 0.180 / 0.174 | 0.032 / 0.030 | 0.0483 / 0.0454 | 0.269 / 0.26 | reproduced |

EP > sigma^2 holds in all six samples and theta lies in [0.256, 0.435] (paper: 0.25-0.44): reproduced. `exp5_table1.csv` also reports every other series and return convention, with bootstrap intervals; log returns give lower theta in several samples (Mehra 0.278).

### Risk-free rate (Remark 4.9)

| Quantity | Computed | Paper | Verdict |
|---|---|---|---|
| Constant impatience, nominal / real | 6.73% / 3.49% | 6.73% / 3.2% | reproduced |
| Eq. (46), nominal / real | 4.37% / 1.00% | 4.37% / 1.0% | reproduced |
| Observed nominal / real bill rate | 4.73% / 1.01% | 4.73% / 0.8-2% | reproduced |
| Precautionary term | 0.015% | 0.02% | reproduced |
| b^c per capita, nominal / real | 5.42% / 2.19% | 5.55% / 2.31% | reproduced |
| sigma^c | 1.46% | 1.24% | partially reproduced |

With total (not per-capita) consumption, b^c is 6.59% nominal and 3.36% real (partially reproduced). Using b^c = 2.31% in Eq. (46) gives a real rate of 1.31%.

### Implied impatience volatility and labor-wealth volatility

sigma^{-d eta} = sigma^c - theta lies between -0.42 and -0.24, so the implied covariation with consumption growth is negative in every sample. Under two-component aggregation with a labor share of 2/3, the labor-wealth volatility needed to reach theta is 0.30-0.69 across samples and correlations. The annualized volatility of quarterly changes in credit-card and personal-loan rates is below 0.01 (0.05-0.06 for log changes), far less than that. The predicted premium matches the observed one only if total-wealth volatility is about 1.5 to 2.5 times equity volatility.

## Experiment 6: labor-wealth primitive (Example 5.1, Remark 5.2)

10000 paths, finest mesh 1/1024; files `exp6_*`.

| Property | Result | Verdict |
|---|---|---|
| Price and state-price reconstruction from exact Ito coefficients | orders 0.52, 0.52 | reproduced |
| Volatility identity (48), realized sigma and theta | RMSE orders 0.50, 0.51 | reproduced |
| Constancy of H L - int H Q | order 2.00 | reproduced |
| int_0^inf H Q = y B_0 (horizon 250) | relative error 5e-6 | reproduced |
| Stock clearing with estimated hedge | order 2.31 | reproduced |
| No-labor-income case (Remark 5.2) | same convergence orders | reproduced |

## Experiment 7: labor-income primitive (Example 5.3)

| Property | chi primitive | u = f + offset + eps t | u = 2 f eta/eta_0 | Verdict |
|---|---|---|---|---|
| Realized volatility RMSE order | 0.50 | 0.50 | 0.50 | reproduced |
| int_0^inf H Q against y eta_0 chi_0 (relative error) | 5e-6 | 0.38 | 3e-6 | see below |
| chi >= 0 up to horizon 250 | holds | fails on all paths (first at t = 19.8-22.8) | holds | see below |

The chi primitive and u = 2 f eta/eta_0 reproduce the properties of Example 5.3 over the long horizon. A u that grows linearly in time satisfies Eq. (51) only on a finite horizon: the right-hand inequality eventually fails, chi turns negative and the infinite-horizon identity does not hold (not reproduced for that choice).

## Deviations from the paper

- The paper gives no numerical values for the flows, populations, income, impatience, endowments or meshes in Experiments 1-4, 6 and 7; `src/config.py` holds the chosen values.
- State-tameness: a deterministic endowment value L (bond-financed) makes H L unbounded below because H is unbounded, so it does not meet the paper's uniform lower bound. Experiments 2 and 3 therefore also run the endowment Q = q e^{-at}/H, L = -q e^{-at}/(aH), hedged in the stock, for which H L is bounded.
- Experiment 3: c freezes the impatience rate at the last partition node, and gamma(phi_t) moves like a Brownian path between nodes, so the supremum error of c is of order mesh^0.5, not mesh. At the nodes the order is 0.96.
- Experiment 4: besides the constant share, a state-dependent share is run; its conditional expectations come from a Feynman-Kac partial differential equation (checked by Monte Carlo and by regression), since eta depends on the path and the pair (t, W_t) alone is not a sufficient state.
- Experiment 7: u = 2 f eta/eta_0 is added as a choice that satisfies both inequalities of Eq. (51) at all times.
- Experiment 5: the paper relies on the cited studies and does not specify series or return conventions. The series used are the JST database (release 6), Shiller's annual data, the CRSP value-weighted market factor from the Ken French library, and FRED (bill rate, CPI, personal consumption, lending rates). The series and convention in each Table 1 row above were chosen to follow the cited study's construction; the alternatives are in `exp5_table1.csv`. The inputs b^c, gamma, sigma^c and the consumption risk premium are the paper's values.

## Not reproduced

- O(mesh) supremum convergence of c in the rolling construction (Experiment 3; see above).
- State-tameness for the bond-financed endowment (Experiments 2 and 3; see above).
- The consumption risk premium of 2.38% is taken from the paper's cited source and is not re-estimated: it requires the wealth-consumption model of Lustig et al.
