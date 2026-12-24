"""Experiment parameters for J. A. Londoño, "Short-horizon Duesenberry equilibrium".

The paper states no numerical parameter values for its theoretical examples; those
values are marked "not specified in the paper" and satisfy Assumptions 2.1 and 3.7.
"""

SEED = 20260316  # master random seed (-); not specified in the paper

# --- Environment of Examples 5.1 and 5.3 (two-factor flow) ---------------------------
FLOW_THETA_2D = 0.5  # mean-reversion speed of the 2-D flow (1/year); not specified in the paper
FLOW_MEAN_2D = (0.0, 0.0)  # mean-reversion level of the 2-D flow; not specified in the paper
FLOW_VOL_2D = 0.15  # constant diffusion matrix 0.15*I (1/sqrt(year)); not specified in the paper
HORIZON_2D = 2.0  # simulation horizon T of Examples 5.1 and 5.3 (years); not specified in the paper
GRID_LIMIT_2D = 4.0  # half-width of the Gaussian population grid; not specified in the paper
GRID_POINTS_2D = 9  # population grid points per dimension (-); not specified in the paper
GRID_STD_2D = 1.0  # std of the Gaussian population density; not specified in the paper
GAMMA_2D_BASE = 0.03  # lower impatience rate gamma_min (1/year); not specified in the paper
GAMMA_2D_RANGE = 0.05  # range of tanh impatience (1/year); not specified in the paper
INCOME_2D_COEF = (0.2, 0.1)  # exponent of I(x)=exp(a.x); not specified in the paper

# --- Experiment 1: Brownian-flow population dynamics (Section 2) ---------------------
E1_THETA = 1.0  # mean-reversion speed (1/year); not specified in the paper
E1_MEAN = (0.2, -0.1)  # mean-reversion level; not specified in the paper
E1_VOL = 0.15  # constant diffusion 0.15*I (1/sqrt(year)); not specified in the paper
E1_H0 = 0.02  # base population growth rate (1/year); not specified in the paper
E1_H1 = 0.10  # amplitude of tanh(x1) growth rate (1/year); not specified in the paper
E1_F_DECAY = 0.3  # k in f(t,x)=exp(-kt) sin(x1) exp(-|x|^2/4) (1/year); not specified in the paper
E1_HORIZON = 1.0  # horizon T (years); not specified in the paper
E1_DT_EXPONENTS = (6, 7, 8, 9, 10)  # dt = 2^-k mesh refinement; not specified in the paper
E1_REF_DT_EXPONENT = 14  # reference Brownian mesh 2^-14; not specified in the paper
E1_GRID_POINTS = 40  # continuous-population grid points per dimension; not specified in the paper
E1_GRID_LIMIT = 3.0  # half-width of the continuous population grid; not specified in the paper
E1_ATOMS = ((-1.0, 0.5), (0.0, 0.0), (0.8, -0.4), (1.5, 1.0))  # discrete atoms; not specified
E1_ATOM_WEIGHTS = (0.2, 0.4, 0.25, 0.15)  # discrete weights (-); not specified in the paper
E1_PATHS = 1000  # paths for pathwise identity studies (-); not specified in the paper
E1_CHUNK = 100  # paths per chunk (-); memory control
E1_CHUNK_FULL = 4  # paths per chunk with --full (-); memory control
E1_AGG_POINTS = 8  # grid points per dimension of the multi-path aggregate studies; not specified
E1_AGG_POINTS_FULL = 40  # the same with --full (-); not specified in the paper
E1_KS_PATHS = 20000  # paths per sample of the KS homogeneity test (-); not specified in the paper
E1_KS_DT_EXPONENT = 8  # dt = 2^-8 of the KS test; not specified in the paper
E1_KS_REPLICATIONS = 50  # independent repetitions of the KS test (-); not specified in the paper
E1_KS_TIMES = (0.25, 0.75)  # (s, t) of the temporal-homogeneity test; not specified in the paper
E1_KS_POINTS = ((-1.0, 0.5), (0.8, -0.4))  # states x of the KS test; not specified in the paper
E1_FLOW_TIMES = (0.0, 0.296875, 0.90625)  # (r, s, t), multiples of 2^-6; not specified
E1_RESTART_PAIRS = ((0.25, 0.5), (0.3125, 0.40625), (0.5, 0.5))  # (t, u) of Eq. (6); not specified
E1_FLOW_TIMES_OFF = (0.1, 0.45, 0.95)  # (r, s, t) off the coarse meshes; not specified
E1_RESTART_PAIRS_OFF = ((0.3, 0.45), (0.55, 0.3))  # (t, u) off the coarse meshes; not specified
E1_GRID_PATHS = 4  # paths of the 40x40 continuous-population study (-); not specified
E1_ZETA_DECAY = 1.0  # zeta_u = e^{-u} in the Assumption 2.7 field (1/year); not specified

# --- Experiments 2 and 3: market and endowment (Section 3) ---------------------------
RATE = 0.02  # constant short rate r (1/year); not specified in the paper
THETA = 0.30  # constant market price of risk vartheta; not specified in the paper
STOCK_VOL = 0.18  # stock volatility sigma (1/sqrt(year)); not specified in the paper
ENDOWMENT_DECAY = 0.05  # a in Q_t = q e^{-at} (1/year), a + r > 0; not specified in the paper
TYPES = (-1.0, -0.25, 0.5, 1.25)  # type states x_i; not specified in the paper
TYPE_WEIGHTS = (0.3, 0.3, 0.25, 0.15)  # mu = sum w_i delta_{x_i}; not specified in the paper
TYPE_WEALTH = (0.5, 1.0, 2.0, 4.0)  # y(x_i) = xi_0 - L_0 > 0; not specified in the paper
TYPE_ENDOWMENT = (0.3, 0.5, 0.6, 0.8)  # q(x_i) > 0 endowment rate; not specified in the paper

# --- Experiment 2: optimal consumption and investment (Theorem 3.8) ------------------
E2_PREFERENCES = ((0.3, 0.2), (0.5, 0.1), (0.7, 0.05))  # (alpha, beta); not specified
E2_UTILITY_SCALE = 1.0  # c in U1 = c e^{-beta t} y^alpha (-); not specified in the paper
E2_HORIZONS = (0.5, 1.0, 5.0, 20.0)  # horizons T (years); not specified in the paper
E2_MC_PATHS = 200000  # paths for budget and utility estimates (-); not specified in the paper
E2_MC_STEPS = 200  # time steps per horizon for time integrals; not specified in the paper
E2_CHUNK = 10000  # paths processed per chunk (-); memory control
E2_PATHWISE_PATHS = 2000  # paths for pathwise identity studies (-); not specified in the paper
E2_PATHWISE_CHUNK = 250  # pathwise paths processed per chunk (-); memory control
E2_DT_EXPONENTS = (6, 8, 10, 12)  # dt = 2^-k for identity (13); not specified in the paper
E2_PATHWISE_HORIZON = 1.0  # horizon of the pathwise studies (years); not specified in the paper
# (stock multiple m, consumption multiple lambda) of proportional strategies; not specified
E2_PROPORTIONAL = ((0.0, 1.0), (0.5, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 1.5), (1.0, 2.0))
E2_CONSUMPTION_SCALES = (0.5, 0.8, 1.2, 1.5)  # c~ = lambda c, bond-financed difference; not specified
E2_DETERMINISTIC_SE = 1e-6  # budget standard error below which a budget is deterministic; not specified
E2_ACCOUNT_FLOOR = 0.5  # account/candidate ratio that ends a consumption deviation (-); not specified
E2_CONSUMPTION_TILTS = (-0.8, 0.8)  # c~ = c (1 + k (t/T - 1/2)); not specified in the paper

# --- Experiment 3: rolling short-horizon construction (Theorem 4.2) ------------------
E3_FLOW_DRIFT = 0.1  # rho in phi = x + rho t + varrho W (1/year); not specified in the paper
E3_FLOW_VOL = 0.5  # varrho != 0 (1/sqrt(year)); not specified in the paper
E3_GAMMA_LO = 0.05  # gamma_lo > 0 (1/year); not specified in the paper
E3_GAMMA_HI = 0.60  # gamma_hi (1/year); not specified in the paper
E3_HORIZON = 1.0  # horizon T (years); not specified in the paper
E3_REF_DT_EXPONENT = 14  # reference mesh of the impatience integral 2^-14; not specified
E3_MESH_EXPONENTS = (3, 4, 5, 6, 7, 8, 9, 10)  # partition meshes 2^-k; not specified in the paper
E3_EVAL_DT_EXPONENT = 12  # grid 2^-12 on which processes are compared; not specified
E3_PATHS = 2000  # paths for pointwise convergence (-); not specified in the paper
E3_FINANCE_PATHS = 10000  # paths for the financing identity (13) (-); not specified in the paper
E3_FINANCE_DT_EXPONENTS = (6, 8, 10, 12)  # dt = 2^-k for identity (13); not specified
E3_CHUNK = 250  # paths per chunk (-); memory control

# --- Experiment 4: equilibrium construction (Theorem 4.6) ----------------------------
E4_FLOW_DRIFT = 0.1  # rho (1/year); not specified in the paper
E4_FLOW_VOL = 0.3  # varrho (1/sqrt(year)); not specified in the paper
E4_GAMMA_LO = 0.10  # gamma_lo (1/year); not specified in the paper
E4_GAMMA_HI = 0.30  # gamma_hi (1/year); not specified in the paper
E4_INCOME_LEVEL = 1.0  # I_0 in I(x) = I_0 e^{k x}; not specified in the paper
E4_INCOME_COEF = 0.1  # k in I(x) and y(x); not specified in the paper
E4_ENDOWMENT_SHARE = 0.6  # constant lambda in Q = lambda I; not specified in the paper
E4_SHARE_AMPLITUDE = 0.25  # lambda(x) = lambda + A tanh(x), state-dependent variant; not specified
E4_GRID_POINTS = 21  # population grid points (-); not specified in the paper
E4_GRID_LIMIT = 3.0  # half-width of the population grid; not specified in the paper
E4_HORIZON = 2.0  # horizon T (years); not specified in the paper
E4_LONG_HORIZON = 150.0  # horizon for eta -> 0 and Eqs. (34), (38) (years); not specified
E4_LONG_DT = 0.05  # time step of the long-horizon run (years); not specified in the paper
E4_LONG_PATHS = 4000  # paths of the long-horizon run (-); not specified in the paper
E4_DT_EXPONENTS = (7, 9, 11)  # dt = 2^-k refinement; not specified in the paper
E4_PATHS = 10000  # paths (-); not specified in the paper
E4_WINDOW = 0.0625  # realized-covariation window (years); not specified in the paper
E4_CHUNK = 500  # paths per chunk (-); memory control
E4_PDE_W_LIMIT = 8.0  # half-width of the w-grid of the Feynman-Kac PDE; not specified
E4_PDE_W_POINTS = 401  # w-grid points of the PDE (-); not specified in the paper
E4_PDE_DT = 2.0**-7  # time step of the PDE (years); not specified in the paper
E4_PDE_TAIL = 30.0  # PDE terminal time is T + tail/gamma_lo (-); not specified in the paper
E4_REGRESSION_TIME = 1.0  # date t of the least-squares Monte Carlo check (years); not specified
E4_REGRESSION_DEGREE = 4  # polynomial degree in W_t of that regression (-); not specified

# --- Experiments 6 and 7: explicit parametrizations (Section 5) ----------------------
E67_DT_EXPONENTS = (6, 8, 10)  # dt = 2^-k refinement; not specified in the paper
E67_PATHS = 10000  # Monte Carlo paths (-); not specified in the paper
E67_CHUNK = 250  # paths per chunk (-); memory control
E67_WINDOW = 0.0625  # realized-covariation window (years); not specified in the paper
E67_LONG_HORIZON = 250.0  # horizon for the infinite-horizon identities (years); not specified
E67_LONG_DT = 0.05  # time step of the long-horizon run (years); not specified in the paper
E67_LONG_PATHS = 1000  # paths of the long-horizon run (-); not specified in the paper
E6_B_DECAY = 0.1  # b in B_t(x) = B_0(x) e^{-bt} (1/year); not specified in the paper
E6_B_LEVEL = 0.4  # amplitude of B_0(x) = 0.4(1+tanh x1)/2 + 0.05; not specified in the paper
E6_B_FLOOR = 0.05  # floor of B_0(x) (-); not specified in the paper
E67_CHECK_POINTS = ((0.0, 0.0), (-4.0, -4.0), (-4.0, 4.0), (4.0, -4.0), (4.0, 4.0))  # atoms where
# type-level bounds are checked; not specified in the paper
E7_CHI_DECAY = 0.1  # c in chi_t = chi_0 e^{-ct} (1/year); not specified in the paper
E7_CHI_MASS = 0.25  # int y chi_0 dmu, small enough for condition (50); not specified
E7_F_MASS = 0.2  # int y f dmu of the u-primitive construction; not specified in the paper
E7_U_OFFSET = 0.05  # (u_0 - f) int y dmu (-); not specified in the paper
E7_U_SLOPE = 0.001  # eps int y dmu (1/year), keeps int y u dmu < 1; not specified in the paper

# --- Experiment 5: empirical decompositions (Table 1, Remarks 4.8-4.9) ----------------
E5_PERIODS = (  # (sample label, first year, last year) of Table 1
    ("Mehra 1889-2000", 1889, 2000),
    ("Jorda et al. 1870-2015", 1870, 2015),
    ("Jorda et al. 1963-2015", 1963, 2015),
    ("Campbell 1891-1995", 1891, 1995),
    ("Campbell 1947-1996", 1947, 1996),
    ("Campbell 1970-1996", 1970, 1996),
)
# Table 1 values: (sigma_Sigma, HatEP = sigma^2, EP, theta)
E5_TABLE1 = (
    (0.186, 0.035, 0.069, 0.37),
    (0.192, 0.037, 0.0694, 0.36),
    (0.163, 0.027, 0.0569, 0.35),
    (0.186, 0.035, 0.0474, 0.25),
    (0.155, 0.024, 0.0678, 0.44),
    (0.174, 0.030, 0.0454, 0.26),
)
E5_THETA_RANGE = (0.25, 0.44)  # range of implied vartheta stated in Remark 4.9
E5_NOMINAL_CONSUMPTION_GROWTH = 0.0555  # b^c nominal (Remark 4.9)
E5_REAL_CONSUMPTION_GROWTH = 0.0231  # b^c real (Remark 4.9)
E5_IMPATIENCE = 0.012  # gamma (1/year), Remark 4.9
E5_CONSUMPTION_VOL = 0.0124  # ||sigma^c|| (Remark 4.9)
E5_CONSUMPTION_PREMIUM = 0.0238  # (sigma^c)^T vartheta, nominal (Remark 4.9)
E5_REAL_CONSUMPTION_PREMIUM = 0.022  # real consumption risk premium (Remark 4.9)
E5_REAL_DRIFT = 0.02  # rounded real b^c used in the real computation (Remark 4.9)
E5_PAPER_RATES = {"const_nominal": 0.0673, "const_real": 0.032,
                  "het_nominal": 0.0437, "het_real": 0.010, "observed_nominal": 0.0473}
E5_OBSERVED_REAL_RANGE = (0.008, 0.02)  # post-war real short rate range (Remark 4.9)
E5_RATE_SAMPLE = (1952, 2011)  # 1952.I-2011.IV observed rate window (Remark 4.9)
E5_LABOR_SHARE = 2.0 / 3.0  # labor-wealth share P^L/P^W (Remark 4.9)
E5_CORRELATIONS = (-0.5, 0.0, 0.5, 1.0)  # corr(labor, equity wealth) scenarios; not specified
E5_BOOTSTRAP_REPS = 5000  # bootstrap replications for CIs (-); not specified in the paper
E5_BORROWING_SERIES = ("TERMCBCCALLNS", "TERMCBPER24NS")  # FRED credit-card and 24-month
# personal-loan rates; series choice not specified in the paper
E5_CONSUMPTION_SERIES = (  # (FRED id, label, periods per year) of consumption estimates
    ("PCEC", "nominal total PCE", 4),
    ("PCECC96", "real total PCE", 4),
)
E5_POPULATION_SERIES = "B230RC0Q173SBEA"  # FRED population used for per-capita PCE
E5_VOL_RATIOS = (0.5, 1.0, 1.5, 2.0, 2.5)  # sigma^W / sigma^Sigma scenarios in Eq. (45); not specified
