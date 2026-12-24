# Short-horizon Duesenberry equilibrium — replication results

Jaime A. Londoño, "Short-horizon Duesenberry equilibrium" (2026), arXiv:2603.16108v4.

Verdicts: *reproduced* = within 10% of the paper's value with the same sign, or the stated identity or property holds (to rounding, or with a residual that vanishes as the mesh is refined); *not reproduced* = opposite sign, more than 50% away, or the property fails; otherwise *partially reproduced*. Experiments 1-4, 6 and 7 are theoretical: the paper gives no numbers, so the targets are its identities. All parameters are in `src/config.py`.

## Experiment 1: Numerical verification of Brownian-flow population dynamics, cocycle identities, and pathwise aggregation (Section 2, Lemma 2.4, Propositions 2.8-2.9, Corollary 2.10)

Synthetic data. Meshes 2^-6 to 2^-10, 1000 paths (discrete measure with 4 atoms, continuous measure with 64 grid points; a 40x40 grid with 4 paths); KS test with 20000 paths per sample; files `exp1_*`.

| Property | Result | Verdict |
|---|---|---|
| Flow property, Eqs. (3)-(6), Cor. 2.10 on-mesh | max residual 2.2e-15 | reproduced |
| Off-mesh flow and weight cocycle, discrete measure | orders 0.99, 0.99 | reproduced |
| Off-mesh kernel and measure cocycles (indicator sets) | mean-error orders 0.74, 0.53 | reproduced (in mean) |
| Restart identity (6), off-mesh, discrete measure | order 1.00 | reproduced |
| Aggregation formula (7), discrete measure | residual order 0.58 | reproduced |
| Stochastic term of Eq. (7) against quadratic covariation | error order 0.50 | reproduced |
| Proposition 2.9, continuous measure | residual order 0.99, drift error 1.00, diffusion error 0.50 | reproduced |
| Restarted aggregate (Corollary 2.10), off-mesh | order 0.51 | reproduced |
| Temporal homogeneity (two-sample KS) | 100 tests (50 repetitions, 2 coordinates): rejection frequency 0.06 at 5%, median p 0.53 (the single tests reported in `exp1_homogeneity.csv` have p = 0.15 and 0.024) | reproduced |

Indicator functions are discontinuous, so single paths near a set boundary keep an off-mesh error of order one; only the frequency of such paths falls with the mesh.

## Experiment 2: Numerical verification of the optimal consumption-investment theorem for a heterogeneous population (Theorem 3.8, Corollary 3.9)

Synthetic data. 200000 paths for budgets and utilities, 2000 paths and meshes 2^-6 to 2^-12 for the pathwise identities, horizons 0.5, 1, 5 and 20; files `exp2_*`.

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

## Experiment 3: Short-horizon rolling construction and its vanishing-mesh limit (Definition 4.1, Theorem 4.2, Corollary 4.3)

Synthetic data. Partition meshes 2^-3 to 2^-10, reference mesh 2^-14, 2000 paths (10000 for Eq. (13)); files `exp3_*`.

| Property | Result | Verdict |
|---|---|---|
| xi and pi converge to Theorem 4.2 | orders 0.98, 0.98 | reproduced |
| c converges, at partition nodes | order 0.96 | reproduced |
| c converges, supremum over all times | order 0.43 (finest error 0.050) | reproduced (Theorem 4.2 states pointwise convergence, without a rate) |
| Financing identity (13) for the limit, 10000 paths | orders 0.49 (both endowments) | reproduced |
| Loading: analytic integral against H c | max difference 6.7e-16 | reproduced |
| Loading: numerical time derivative | max difference 0.010 | reproduced |
| Wealth and portfolio aggregates (Cor. 4.3) | max residual 5.6e-16 | reproduced |
| Admissibility xi >= L | min xi - L = 0.17 > 0 | reproduced |
| State-tameness, state-price endowment | min H xi = -13 | reproduced |
| State-tameness, bond-financed endowment | H L has no uniform lower bound | not reproduced |

## Experiment 4: Construction and verification of a short-horizon Duesenberry equilibrium: endogenous state price, market price process, market clearing, and absence of state-tame arbitrage (Theorem 4.6, Definition 4.4)

Synthetic data. Two endowment shares Q/I (constant and state-dependent); meshes 2^-7 to 2^-11, T = 2, 10000 paths, 21 types; long-horizon checks to T = 150 with 4000 paths; files `exp4_*`.

| Property | Constant share | State-dependent share | Verdict |
|---|---|---|---|
| Compatibility (33) residual | 0 | 0 | reproduced |
| H_0 = 1 | 2.2e-16 | 2.2e-16 | reproduced |
| b + delta - r = sigma theta | 2.0e-16 | 1.5e-6 | reproduced |
| Commodity and money clearing | 8.9e-16 | 8.9e-16 | reproduced |
| Stock clearing, exact hedge | 1.3e-15 | 7.8e-16 | reproduced |
| Stock clearing, hedge estimated from covariation | 1.8e-8 (order 2.09) | 0.19 (order 0.54) | reproduced |
| P > 0 (minimum) | 1.70 | 0.77 | reproduced |
| eta non-increasing (largest increment) | -2.2e-4 | -2.2e-4 | reproduced |
| Bounds (34), (38): E int H Q <= eta_0 = 4.878 | 2.927 | 3.271 | reproduced |
| eta_T / eta_0 at T = 150 (max) | 7e-10 | 7e-10 | reproduced |
| Smooth Market Condition (35), kappa = theta / sigma | 1 | between -0.08 and 0.53 | reproduced |
| Realized sigma and theta against Ito coefficients (RMSE order) | 0.50, 0.51 | 0.50, 0.51 | reproduced |

## Experiment 5: Empirical evaluation of the equity-premium and risk-free-rate decompositions: reproducing Table 1 and the interest-rate calculations of Remarks 4.8-4.9

Public annual, quarterly and monthly data; sources under Deviations; files `exp5_*`.

### Table 1 (computed / paper)

| Sample (series, returns) | sigma | sigma^2 | EP | theta | Verdict |
|---|---|---|---|---|---|
| Mehra 1889-2000 (Shiller, arithmetic) | 0.182 / 0.186 | 0.033 / 0.035 | 0.0625 / 0.069 | 0.344 / 0.37 | reproduced |
| Jorda et al. 1870-2015 (JST, arithmetic) | 0.185 / 0.192 | 0.034 / 0.037 | 0.0622 / 0.0694 | 0.336 / 0.36 | EP partially reproduced, others reproduced |
| Jorda et al. 1963-2015 (JST, arithmetic) | 0.163 / 0.163 | 0.027 / 0.027 | 0.0569 / 0.0569 | 0.349 / 0.35 | reproduced |
| Campbell 1891-1995 (Shiller, log) | 0.176 / 0.186 | 0.031 / 0.035 | 0.0451 / 0.0474 | 0.256 / 0.25 | sigma^2 partially reproduced, others reproduced |
| Campbell 1947-1996 (CRSP quarterly, log) | 0.158 / 0.155 | 0.025 / 0.024 | 0.0689 / 0.0678 | 0.435 / 0.44 | reproduced |
| Campbell 1970-1996 (CRSP quarterly, log) | 0.180 / 0.174 | 0.032 / 0.030 | 0.0483 / 0.0454 | 0.269 / 0.26 | reproduced |

sigma^2 is the proxy prediction of the premium. EP > sigma^2 holds in all six samples and theta lies in [0.256, 0.435] (paper: 0.25-0.44): reproduced. `exp5_table1.csv` also reports every other series and return convention, with bootstrap intervals; log returns give lower theta in several samples (Mehra 0.278).

### Risk-free rate (Remark 4.9)

| Quantity | Computed | Paper | Verdict |
|---|---|---|---|
| Constant impatience, nominal / real | 6.73% / 3.49% | 6.73% / 3.2% | reproduced |
| Eq. (46), nominal / real | 4.37% / 1.00% | 4.37% / 1.0% | reproduced |
| Observed nominal / real bill rate | 4.73% / 1.01% | 4.73% / 0.8-2% | reproduced |
| Precautionary term | 0.015% | 0.02% | reproduced |
| b^c per capita, nominal / real | 5.42% / 2.19% | 5.55% / 2.31% | reproduced |
| sigma^c (per capita, real / nominal) | 1.46% / 1.71% | 1.24% | partially reproduced |

With total (not per-capita) consumption, b^c is 6.59% nominal and 3.36% real (partially reproduced). Using b^c = 2.31% in Eq. (46) gives a real rate of 1.31%.

### Implied impatience volatility and labor-wealth volatility

sigma^{-d eta} = sigma^c - theta lies between -0.42 and -0.24, so the implied covariation with consumption growth is negative in every sample (-0.006 to -0.003 per year). This requires the loading to be about 17-34 times as volatile as consumption and to move against it; these data do not observe the loading, so the requirement cannot be tested directly. Under two-component aggregation with a labor share of 2/3, the labor-wealth volatility needed to reach theta is 0.30-0.69 across samples and correlations. The predicted premium (Eq. (45)) matches the observed one only if total-wealth volatility is about 1.5 to 2.7 times equity volatility. With the paper's inputs, the consumption risk premium of 2.38% is about 155 times the precautionary term of a homogeneous population, which is the amplification that a negative covariation has to deliver.

The paper states that household borrowing rates are higher and more volatile than market rates:

| Lending rate (FRED) | Mean / bill | Volatility of changes / bill | Verdict |
|---|---|---|---|
| Credit card (`TERMCBCCALLNS`) | 14.7% / 2.4% | 0.0083 / 0.0085 | higher: reproduced; more volatile: not reproduced |
| 24-month personal loan (`TERMCBPER24NS`) | 12.9% / 4.4% | 0.0077 / 0.0203 | higher: reproduced; more volatile: not reproduced |

Their log changes have annualized volatility 0.05-0.06. Read as a first-order price sensitivity, a labor-wealth volatility of 0.30-0.69 from these rates alone would need a duration of 36-89 years.

## Experiment 6: Simulation of the labor-wealth-primitive parametrization of a short-horizon Duesenberry equilibrium (Example 5.1, Remark 5.2)

Synthetic data. Meshes 2^-6 to 2^-10, T = 2, 10000 paths; long-horizon identities to T = 250 with 1000 paths (5000 values over paths and types); files `exp6_*`.

| Property | Result (finest mesh) | Verdict |
|---|---|---|
| L <= 0, Q >= 0 | max L = -0.20, min Q = 0.032 | reproduced |
| Bound on H L by B_0 y | largest ratio 1.000000 (attained at t = 0) | reproduced |
| Constancy of H L - int H Q | relative 9e-10, order 2.00 | reproduced |
| int_0^inf H Q = y B_0 | relative error 5e-6 | reproduced |
| P > 0 | min 12.3 | reproduced |
| Volatility identity (48), exact Ito coefficients: kappa = 1 | kappa - 1 = 0 | reproduced |
| Realized sigma and theta against Eq. (48) | relative RMSE 0.22, orders 0.50, 0.51 | reproduced |
| Price and state-price reconstruction from Ito coefficients | orders 0.52, 0.52 | reproduced |
| Non-degeneracy (49) | smallest value 0.033 > 0 | reproduced |
| Commodity, money and stock clearing (exact hedge) | max residual 6.7e-16 | reproduced |
| Stock clearing, estimated hedge | max residual 2.5e-9, order 2.31 | reproduced |
| No-labor-income case (Remark 5.2): Q = L = 0, P = eta / H | residuals <= 4.4e-16 | reproduced |

## Experiment 7: Simulation of the labor-income-primitive parametrization of a short-horizon Duesenberry equilibrium (Example 5.3)

Synthetic data, same environment and configuration as Experiment 6; files `exp7_*`.

| Property | chi primitive | u = f + offset + eps t | u = 2 f eta/eta_0 | Verdict |
|---|---|---|---|---|
| Q >= 0, L <= 0 (min Q, max L) | 0.10, -0.64 | 0.047, -0.59 | 0.062, -0.55 | reproduced |
| Bound on H L by eta_0 y chi_0 (largest ratio) | 1.000000 | 1.000000 | 1.000000 | reproduced |
| int y chi < 1, int y u < 1 (max) | 0.25, 0.71 | 0.20, 0.25 | 0.20, 0.40 | reproduced |
| P > 0 (min) | 12.6 | 12.9 | 13.1 | reproduced |
| Realized volatility against Eq. (48) (RMSE order) | 0.50 | 0.50 | 0.50 | reproduced |
| Commodity, money, stock clearing (max residual) | 6.7e-16 | 6.7e-16 | 6.7e-16 | reproduced |
| Eq. (51) slack on [0, 2] (left, right; min) | - | 0.050, 0.109 | 0.102, 0.102 | reproduced |
| Recovered chi >= 0, d chi / dt <= 0 (min chi, max slope) | - | 0.0070, -1.4e-4 | 0.0065, -3.0e-4 | reproduced on [0, 2] |
| u = chi + (eta / d eta) d chi (max residual, order) | - | 4.1e-6, 0.85 | 1.0e-5, 0.81 | reproduced |
| int_0^inf H Q = y eta_0 chi_0 (relative error, T = 250) | 5e-6 | 0.38 | 3e-6 | not reproduced for the linear u |
| chi >= 0 up to T = 250 | holds | fails on all paths (first at t = 19.8-22.8) | holds | not reproduced for the linear u |

The chi primitive and u = 2 f eta/eta_0 satisfy the properties of Example 5.3 over the long horizon. A u that grows linearly in time from u_0 > f satisfies Eq. (51) only on a finite horizon: the right-hand inequality eventually fails, chi turns negative and the infinite-horizon identity does not hold. This follows from Eq. (51): since eta_t tends to 0, a non-decreasing u has int_0^inf (-d eta) u >= eta_0 u_0, which exceeds eta_0 f whenever u_0 > f. The paper offers a non-decreasing u with u_0 >= f as a case where the left inequality holds; the right inequality then holds at all times only if u = f.

## Deviations from the paper

- The paper gives no numerical values for the flows, populations, income, impatience, endowments or meshes in Experiments 1-4, 6 and 7; `src/config.py` holds the chosen values.
- Experiment 1: the paper specifies no grid or path count. A 40x40 grid of types on 1000 paths exceeded the replication's time limit (estimated 2.4 hours on one CPU), so the 1000-path study of the continuous measure uses an 8x8 grid and the 40x40 grid is run on 4 paths. `python -m exp.exp1_flow_aggregation --full` runs the 40x40 grid on 1000 paths.
- State-tameness: a deterministic endowment value L (bond-financed) makes H L unbounded below because H is unbounded, so it does not meet the paper's uniform lower bound. Experiments 2 and 3 therefore also run the endowment Q = q e^{-at}/H, L = -q e^{-at}/(aH), hedged in the stock, for which H L is bounded.
- Population growth is h = 0 (Lambda = 1) in Experiments 2-4, 6 and 7; the weights of Eq. (47) are then the population weights, so A_t(x), which the paper does not define explicitly, reduces to the constant 1. The labor-wealth primitive B_t(x) of Example 5.1 is deterministic.
- Experiment 3: the paper states pointwise convergence without a rate. xi and pi converge at order O(mesh), as does c at partition nodes (order 0.96), but the supremum of the error of c over all times does not (order 0.43): c freezes the impatience rate at the last partition node, and gamma(phi_t) moves like a Brownian path between nodes, which gives an order of about mesh^0.5.
- Experiment 4: besides the constant share, a state-dependent share is run; its conditional expectations come from a Feynman-Kac partial differential equation (checked by Monte Carlo and by regression), since eta depends on the path and the pair (t, W_t) alone is not a sufficient state.
- Experiment 7: in the linear case u_0 - f and eps are scaled by 1 / int y dmu, which keeps int y u dmu < 1. u = 2 f eta/eta_0 is added as a choice that satisfies both inequalities of Eq. (51) at all times.
- Experiment 5: the paper's arithmetic for the real constant-impatience rate (2.31% + 1.2% - 0.015%) gives 3.49%, while it reports about 3.2%.
- Experiment 5: the paper relies on the cited studies and does not specify series or return conventions. The series used are the JST database (release 6), Shiller's annual data, the CRSP value-weighted market factor from the Ken French library, FRED (bill rate, personal consumption, population, lending rates) and the Massive inflation series (CPI). The JST U.S. equity returns start in 1872, so the row 1870-2015 covers 1872-2015. The series and convention in each Table 1 row above were chosen to follow the cited study's construction; the alternatives are in `exp5_table1.csv`. The inputs b^c, gamma, sigma^c and the consumption risk premium are the paper's values.

## Not reproduced

- State-tameness for the bond-financed endowment (Experiments 2 and 3; see above).
- Higher volatility of household borrowing rates than of the bill rate (Remark 4.9): not found in the two lending-rate series (Experiment 5). The paper does not specify the series or the volatility measure, and the cause of the difference was not identified.
- Properties of the linear-u construction over long horizons (Experiment 7; see above).
- The consumption risk premium of 2.38% is taken from the paper's cited source and is not re-estimated: it requires the wealth-consumption model of Lustig et al.
