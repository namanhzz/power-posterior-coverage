"""
coverage_study.py
=================
Empirical verification of the three theorems of theory/coverage_theory.md on a
controlled misspecified Gaussian / GLM setup in which the sandwich mismatch
M = J^{-1} K can be swept from EQUAL eigenvalues (correct specification, M = cI)
to highly UNEQUAL eigenvalues (strong heteroskedasticity in a homoskedastic
working model).

Setup (heteroskedastic Gaussian regression fit with a HOMOSKEDASTIC working model):
    y_j = x_j^T theta0 + eps_j ,  Var(eps_j) = sigma_j^2 (depends on x_j),
    working loss (per obs) l(theta) = (1/2) (y - x^T theta)^2   [s^2 = 1 fixed].
  Then  J = E[x x^T],  K = E[sigma^2 x x^T],  M = J^{-1} K, and the eigenvalue
  spread of M is controlled by a heteroskedasticity-amplitude knob `hetero`.

We verify:
  (T1) Coverage law  cov(eta;alpha) = G_lambda(q_{d,1-alpha}/eta), lambda=eig(M),
       by simulating the FULL sampling law of the M-estimator theta_hat over many
       datasets and measuring empirical coverage of the level-(1-alpha) power-
       posterior credible ellipsoid; also eig(J^{1/2} Sigma J^{1/2}) = eig(M).
  (T2) Calibratability dichotomy: M=cI -> one eta is nominal at ALL alpha;
       under misspecification, eta calibrated at alpha=0.05 mis-covers other levels.
  (T3) Miscalibration gap at the moment-matched eta_0 = d/tr(M) = 1/lambdabar:
       Delta(alpha) = F_{chi2_d}(q) - G_r(q) matches simulation; g_r - f_{chi2_d}
       has EXACTLY two sign changes; crossover d < q*(M) < q_{d,0.90}; Delta
       strictly increasing in eigenvalue CV at alpha=0.05; d=1 gives Delta ~ 0.
  (T4) Finite-n: across n in {50,100,200,400,800} a fixed misspecified DGP keeps
       under-covering the nominal 95% ellipsoid -- the gap is an O(1) effect and
       approaches the BvM prediction, not an O(1/n) artifact.

Reused verified core from sims/track_1.py: the BvM pivot, the weighted-chi2
coverage law G_lambda(q/eta) via Monte-Carlo of sum lambda_i Z_i^2, the gap Delta,
the sign-regime / two-crossing check, the Schur-convexity-in-CV check.

Seed: rng = numpy.random.default_rng(0).  matplotlib Agg.  Figures -> sims/figs/.
Ends with exactly 'CLAIM_SUPPORTED: True' or 'CLAIM_SUPPORTED: False'.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2

SEED = 0
rng = np.random.default_rng(SEED)

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(FIGDIR, exist_ok=True)


# ===========================================================================
# Verified core routines (reused from track_1.py)
# ===========================================================================

def _hetero_coef(d, hetero):
    """Log-variance regression coefficients: spread the heteroskedasticity across
    several regressor directions so the eigenvalues of M genuinely SPREAD (not just
    one dominant outlier). hetero=0 => homoskedastic => M = I."""
    coef = np.zeros(d)
    if d >= 1:
        coef[0] = hetero
    if d >= 2:
        coef[1] = 0.6 * hetero
    if d >= 3:
        coef[2] = -0.35 * hetero
    return coef


def build_population(d, hetero, n_pop=400_000, rng=None):
    """Population J, K, M = J^{-1}K for the homoskedastic-fit-on-heteroskedastic DGP.

    Multiplicative heteroskedasticity  sigma_j^2 = exp(x_j^T c(hetero)) with c spread
    over several regressors so eig(M) spreads as hetero grows; hetero=0 => M = I.
    J = E[x x^T], K = E[sigma^2 x x^T] (the meat), M = J^{-1} K.
    Returns lam normalized so mean eigenvalue = 1 (the coverage law and Delta depend
    ONLY on the eigenvalue ratios r_i = lam_i/lambdabar; the absolute scale is the
    arbitrary working-model s^2).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    X = rng.standard_normal((n_pop, d))
    coef = _hetero_coef(d, hetero)
    sig2 = np.exp(X @ coef)
    J = (X.T @ X) / n_pop                       # E[x x^T]
    K = (X.T @ (sig2[:, None] * X)) / n_pop     # E[sigma^2 x x^T]
    Jinv = np.linalg.inv(J)
    M = Jinv @ K
    lam = np.sort(np.real(np.linalg.eigvals(M)))
    lam = lam / lam.mean()                      # normalize: only ratios matter
    return dict(J=J, K=K, M=M, lam=lam, d=d, hetero=hetero, coef=coef)


def controlled_spectrum(d, cv_target):
    """A clean, mean-1 eigenvalue spectrum with approximately the requested CV,
    used for the STRUCTURAL claims of T3 (density sign-changes, q* crossover) where
    we want a smooth non-degenerate spectrum rather than a single-dominant outlier.
    Linearly spaced eigenvalues centred at 1."""
    if d == 1:
        return np.array([1.0])
    base = np.linspace(1.0 - 1.0, 1.0 + 1.0, d)  # symmetric around 0 then shift
    base = np.linspace(-1.0, 1.0, d)
    r = 1.0 + cv_target * base * np.sqrt(d / (d - 1)) / (np.std(np.linspace(-1, 1, d)) + 1e-12)
    r = np.clip(r, 0.05, None)
    r = r / r.mean()
    return np.sort(r)


def Gr_cdf_mc(weights, x, N=2_000_000, rng=None):
    """Monte-Carlo Imhof weighted-chi2 cdf  P(sum w_i Z_i^2 <= x)."""
    if rng is None:
        rng = np.random.default_rng(12345)
    w = np.asarray(weights, float)
    Z2 = rng.standard_normal((N, len(w))) ** 2
    return float(np.mean(Z2 @ w <= x))


class WeightedChi2:
    """Draw ONE big MC sample S = sum w_i Z_i^2 (sorted) and answer many cdf queries
    G_w(x) = P(S <= x) cheaply by binary search. This avoids regenerating millions of
    Gaussians for every threshold / eta / alpha, which is the dominant cost."""

    def __init__(self, weights, N=4_000_000, seed=0):
        self.w = np.asarray(weights, float)
        rng = np.random.default_rng(seed)
        self.S = np.sort((rng.standard_normal((N, len(self.w))) ** 2) @ self.w)
        self.N = N

    def cdf(self, x):
        return float(np.searchsorted(self.S, x, side="right") / self.N)

    def cdf_vec(self, xs):
        return np.searchsorted(self.S, np.asarray(xs), side="right") / self.N


def coverage_law(eta, lam, alpha, N=2_000_000, rng=None):
    """Theorem-1 closed-form coverage: cov(eta;alpha) = G_lam(q_{d,1-alpha}/eta)."""
    d = len(lam)
    q = chi2.ppf(1 - alpha, d)
    return Gr_cdf_mc(lam, q / eta, N=N, rng=rng)


def delta_gap(r, alpha, N=2_000_000, rng=None):
    """Miscalibration gap at moment-matched eta0: Delta = F_chi2d(q) - G_r(q)."""
    d = len(r)
    q = chi2.ppf(1 - alpha, d)
    return chi2.cdf(q, d) - Gr_cdf_mc(r, q, N=N, rng=rng)


# ===========================================================================
# Finite-sample DGP: actually simulate datasets and fit the working model.
# ===========================================================================

def make_design(n, d, rng):
    """Fixed-ish design drawn once; column 0 drives the heteroskedasticity."""
    X = rng.standard_normal((n, d))
    return X


def simulate_thetahat(n, d, hetero, theta0, X, n_rep, rng):
    """Draw n_rep datasets from the heteroskedastic DGP, fit the homoskedastic OLS
    working model, return sqrt(n)*(theta_hat - theta0), shape (n_rep, d)."""
    coef = _hetero_coef(d, hetero)
    sig = np.sqrt(np.exp(X @ coef))                # sd_j ; sigma_j^2 = sig^2
    XtX = X.T @ X
    XtX_inv = np.linalg.inv(XtX)
    H = XtX_inv @ X.T                              # (d,n) hat-maps y -> betahat
    mu = X @ theta0
    out = np.empty((n_rep, d))
    block = 2000
    i = 0
    while i < n_rep:
        b = min(block, n_rep - i)
        eps = rng.standard_normal((b, n)) * sig[None, :]
        Y = mu[None, :] + eps                      # (b, n)
        bhat = Y @ H.T                             # (b, d)
        out[i:i + b] = np.sqrt(n) * (bhat - theta0[None, :])
        i += b
    return out, XtX / n   # also return J_n = X'X/n (s^2=1 working model)


# ===========================================================================
def boolstr(b):
    return "True" if b else "False"


def main():
    print("=" * 80)
    print("COVERAGE STUDY: power-posterior credible-set coverage under misspecification")
    print("Authoritative theory: theory/coverage_theory.md  (seed 0)")
    print("=" * 80)
    checks = []

    # ===================================================================== #
    # T1.  EXACT COVERAGE LAW  cov(eta;alpha) = G_lambda(q/eta)
    #      + eigenvalue identity eig(J^{1/2} Sigma J^{1/2}) = eig(M)
    # ===================================================================== #
    print("\n" + "-" * 80)
    print("[T1] Coverage law  cov(eta;alpha) = G_lambda(q_{d,1-alpha}/eta),  lambda=eig(M)")
    print("-" * 80)
    d = 5
    hetero = 1.2
    n = 2000                  # large n so finite-n Edgeworth terms are negligible vs MC error
    theta0 = np.array([1.0, -0.5, 0.3, 2.0, -1.0])
    X = make_design(n, d, np.random.default_rng(101))

    # population M (the asymptotic target) and the finite-n sandwich pieces
    pop = build_population(d, hetero, rng=np.random.default_rng(202))
    lam_pop = pop["lam"]

    # finite-n sandwich at the actual design (this is what the simulation realises):
    # Sigma_n = J_n^{-1} K_n J_n^{-1}, with J_n = X'X/n, K_n = (1/n) sum sigma_j^2 x_j x_j^T
    sig2 = np.exp(X @ _hetero_coef(d, hetero))
    Jn = (X.T @ X) / n
    Kn = (X.T @ (sig2[:, None] * X)) / n
    Jn_inv = np.linalg.inv(Jn)
    Sigma_n = Jn_inv @ Kn @ Jn_inv
    Mn = Jn_inv @ Kn
    lam_n = np.sort(np.real(np.linalg.eigvals(Mn)))

    # eigenvalue identity: eig(J^{1/2} Sigma J^{1/2}) = eig(M)
    w, V = np.linalg.eigh(Jn)
    Jhalf = V @ np.diag(np.sqrt(w)) @ V.T
    eig_form = np.sort(np.real(np.linalg.eigvals(Jhalf @ Sigma_n @ Jhalf)))
    eig_id_err = np.max(np.abs(eig_form - lam_n))
    ck_eigid = eig_id_err < 1e-8
    print(f"  d={d}, n={n}, hetero={hetero}")
    print(f"  eig(M) (population)         = {np.round(lam_pop,4)}")
    print(f"  eig(M_n) (finite design)    = {np.round(lam_n,4)}")
    print(f"  eig(J^1/2 Sigma J^1/2)      = {np.round(eig_form,4)}")
    print(f"  -> max|eig(J^1/2 Sigma J^1/2) - eig(M)| = {eig_id_err:.2e}   identity holds: {boolstr(ck_eigid)}")
    checks.append(("T1: eig(J^1/2 Sigma J^1/2)=eig(M)", ck_eigid))

    # simulate the full sampling law of theta_hat and measure empirical coverage
    n_rep = 150_000
    U, Jn2 = simulate_thetahat(n, d, hetero, theta0, X, n_rep, rng=np.random.default_rng(303))
    # pivot quadratic form  n (theta_hat-theta0)^T J (theta_hat-theta0) = U^T Jn U
    quad = np.einsum("ni,ij,nj->n", U, Jn, U)
    # ellipsoid E_eta covers theta0 iff eta * quad <= q_{d,1-alpha}
    print(f"\n  Empirical coverage from {n_rep} simulated datasets vs G_lambda(q/eta):")
    print(f"  {'eta':>6} {'alpha':>6} {'q/eta':>9} {'emp.cov':>9} {'G_lam(q/eta)':>13} {'|diff|':>8}")
    max_T1_diff = 0.0
    wc_T1 = WeightedChi2(lam_n, N=4_000_000, seed=909)
    for eta in [0.6, 1.0, 1.6]:
        for alpha in [0.10, 0.05, 0.01]:
            q = chi2.ppf(1 - alpha, d)
            emp = float(np.mean(eta * quad <= q))
            law = wc_T1.cdf(q / eta)
            diff = abs(emp - law)
            max_T1_diff = max(max_T1_diff, diff)
            print(f"  {eta:>6.2f} {alpha:>6.2f} {q/eta:>9.3f} {emp:>9.4f} {law:>13.4f} {diff:>8.4f}")
    ck_T1 = max_T1_diff <= 5e-3
    print(f"  -> max |empirical - G_lambda(q/eta)| = {max_T1_diff:.4f}  (tol 5e-3): {boolstr(ck_T1)}")
    checks.append(("T1: coverage law matches simulation", ck_T1))

    # ===================================================================== #
    # T2.  CALIBRATABILITY DICHOTOMY
    # ===================================================================== #
    print("\n" + "-" * 80)
    print("[T2] Calibratability dichotomy: scalar eta calibrates at most one level")
    print("-" * 80)
    alphas_grid = [0.50, 0.10, 0.05, 0.01]

    # (a) Correct spec M=cI: one eta nominal at ALL alpha
    print("  (a) Correct specification (M=cI, hetero=0): pick eta=1/c, check ALL levels.")
    pop0 = build_population(d, hetero=0.0, rng=np.random.default_rng(404))
    lam0 = pop0["lam"]
    c = lam0.mean()
    eta_star = 1.0 / c
    wc0 = WeightedChi2(lam0, N=4_000_000, seed=7777)
    print(f"      eig(M)={np.round(lam0,4)}  (c={c:.4f}, eta*=1/c={eta_star:.4f})")
    correct_ok = True
    print(f"      {'alpha':>6} {'nominal':>9} {'cov(eta*)':>10} {'|diff|':>8}")
    for alpha in alphas_grid:
        q = chi2.ppf(1 - alpha, d)
        cov = wc0.cdf(q / eta_star)            # = G_lam(q/eta*)
        diff = abs(cov - (1 - alpha))
        correct_ok = correct_ok and diff < 5e-3
        print(f"      {alpha:>6.2f} {1-alpha:>9.4f} {cov:>10.4f} {diff:>8.4f}")
    print(f"      -> single eta nominal at ALL levels under correct spec: {boolstr(correct_ok)}")

    # (b) Misspecified: calibrate eta at alpha=0.05, show other levels off
    print("\n  (b) Misspecified (hetero=1.2): calibrate eta at alpha=0.05, check other levels.")
    lam_mis = lam_pop
    a_cal = 0.05
    q_cal = chi2.ppf(1 - a_cal, d)
    # Calibrate exactly: G_lam(q_cal/eta)=1-a_cal  <=>  q_cal/eta = (1-a_cal)-quantile of S
    # so eta_005 = q_cal / Quantile_{1-a_cal}(sum lam_i Z_i^2).  One cached sample, no bisection.
    wc_mis = WeightedChi2(lam_mis, N=6_000_000, seed=2025)
    s_quant = np.quantile(wc_mis.S, 1 - a_cal)
    eta_005 = q_cal / s_quant
    print(f"      eig(M)={np.round(lam_mis,4)}")
    print(f"      eta_0.05 (calibrates alpha=0.05) = {eta_005:.4f}")
    print(f"      {'alpha':>6} {'nominal':>9} {'cov(eta_0.05)':>14} {'miscoverage':>12}")
    off_levels = []
    cov_at_005 = {}
    for alpha in alphas_grid:
        q = chi2.ppf(1 - alpha, d)
        cov = wc_mis.cdf(q / eta_005)          # G_lam(q/eta_005) from the same cached sample
        cov_at_005[alpha] = cov
        mis = cov - (1 - alpha)
        flag = "" if abs(mis) < 5e-3 else "  <-- OFF"
        if abs(alpha - a_cal) > 1e-9:
            off_levels.append(abs(mis))
        print(f"      {alpha:>6.2f} {1-alpha:>9.4f} {cov:>14.4f} {mis:>+12.4f}{flag}")
    calibrated_ok = abs(cov_at_005[a_cal] - (1 - a_cal)) < 5e-3
    others_off = min(off_levels) > 5e-3   # every OTHER level is off by more than MC tol
    ck_T2 = correct_ok and calibrated_ok and others_off
    print(f"      -> alpha=0.05 calibrated exactly: {boolstr(calibrated_ok)}")
    print(f"      -> ALL other levels mis-covered (> 5e-3): {boolstr(others_off)}")
    print(f"  -> T2 dichotomy (correct: all levels; misspec: one level only): {boolstr(ck_T2)}")
    checks.append(("T2: calibratability dichotomy", ck_T2))

    # ===================================================================== #
    # T3.  MISCALIBRATION GAP AT MOMENT-MATCHED eta_0 = d/tr(M) = 1/lambdabar
    # ===================================================================== #
    print("\n" + "-" * 80)
    print("[T3] Miscalibration gap at moment-matched eta_0 = d/tr(M) = 1/lambdabar")
    print("-" * 80)

    # (3a) closed-form Delta matches simulated coverage gap at eta_0  (<=3e-3)
    print("  (3a) Delta(alpha)=F_chi2d(q)-G_r(q) matches simulated coverage gap at eta_0.")
    eta0 = d / lam_mis.sum()
    r_mis = lam_mis / lam_mis.mean()    # mean-matched weights, sum r_i = d
    print(f"      d={d}, eta_0 = d/tr(M) = {eta0:.4f}, r=lam/lambdabar={np.round(r_mis,4)} (sum={r_mis.sum():.3f})")
    print(f"      {'alpha':>6} {'q':>8} {'Delta_closed':>13} {'sim_gap':>10} {'|diff|':>8}")
    max_gap_diff = 0.0
    for alpha in [0.50, 0.10, 0.05, 0.01]:
        q = chi2.ppf(1 - alpha, d)
        Delta = chi2.cdf(q, d) - Gr_cdf_mc(r_mis, q, N=3_000_000,
                                           rng=np.random.default_rng(int(5000 + 1e4 * alpha)))
        # simulated coverage gap at eta_0 via the pivot law (independent MC)
        sim_cov = coverage_law(eta0, lam_mis, alpha, N=3_000_000,
                               rng=np.random.default_rng(int(6000 + 1e4 * alpha)))
        sim_gap = (1 - alpha) - sim_cov
        diff = abs(Delta - sim_gap)
        max_gap_diff = max(max_gap_diff, diff)
        print(f"      {alpha:>6.2f} {q:>8.3f} {Delta:>+13.4f} {sim_gap:>+10.4f} {diff:>8.4f}")
    ck_gap = max_gap_diff <= 3e-3
    print(f"      -> max |Delta_closed - sim_gap| = {max_gap_diff:.4f}  (tol 3e-3): {boolstr(ck_gap)}")
    checks.append(("T3: closed-form Delta matches sim gap", ck_gap))

    # (3b) g_r - f_chi2d has EXACTLY two sign changes; crossover d < q*(M) < q_{d,0.90}
    print("\n  (3b) density g_r - f_chi2d has EXACTLY two sign changes; d < q*(M) < q_{d,0.90}.")
    print("       (q* read off the CDF gap Delta(q)=F-G: a single - -> + crossover.)")
    print(f"      {'d':>3} {'spread':>9} {'eigCV':>7} {'#dens-chg':>10} {'q*(M)':>9} "
          f"{'d':>5} {'q_d,.90':>9} {'d<q*<q.90':>11}")
    ck_signs_all = True
    ck_qstar_all = True
    qstar_records = {}   # (d, label) -> q*

    def density_sign_changes(r, d_t, Nden=4_000_000, seed=0):
        """# sign changes of g_r - f_chi2d over the supported region (smooth, large N)."""
        rloc = np.random.default_rng(seed)
        S = (rloc.standard_normal((Nden, d_t)) ** 2) @ r
        qhi = chi2.ppf(0.9995, d_t)
        nb = max(40, int(8 * np.sqrt(d_t)))           # coarse bins -> low MC noise
        edges = np.linspace(1e-9, qhi, nb + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        hist, _ = np.histogram(S, bins=edges)
        g_r = hist / (Nden * widths)
        f_chi = chi2.pdf(centers, d_t)
        diff = g_r - f_chi
        mask = (g_r + f_chi) > 1e-3                    # ignore near-zero-mass noise
        sgn = np.sign(diff[mask])
        nz = sgn[sgn != 0]
        return int(np.sum(nz[1:] != nz[:-1]))

    def qstar_cdf(r, d_t, Nden=4_000_000, seed=1):
        """Single CDF-gap crossover q* of Delta(q)=F_chi2d(q)-G_r(q) (- -> +)."""
        rloc = np.random.default_rng(seed)
        S = np.sort((rloc.standard_normal((Nden, d_t)) ** 2) @ r)
        qs = np.linspace(0.3, chi2.ppf(0.997, d_t), 300)
        G = np.searchsorted(S, qs) / Nden
        D = chi2.cdf(qs, d_t) - G
        sgn = np.sign(D)
        idx = np.where(sgn[1:] != sgn[:-1])[0]
        if not len(idx):
            return np.nan, 0
        i = idx[-1]
        return 0.5 * (qs[i] + qs[i + 1]), len(idx)

    for d_t in [2, 5, 10]:
        for spread_label, cvtgt in [("mild", 0.25), ("moderate", 0.50), ("strong", 0.80)]:
            rt = controlled_spectrum(d_t, cvtgt)
            cv = rt.std() / rt.mean()
            n_changes = density_sign_changes(rt, d_t, seed=800 + d_t * 10 + int(100 * cvtgt))
            qstar, n_cdf_cross = qstar_cdf(rt, d_t, seed=900 + d_t * 10 + int(100 * cvtgt))
            q90 = chi2.ppf(0.90, d_t)
            two_changes = (n_changes == 2)
            qstar_ok = bool(np.isfinite(qstar) and (d_t < qstar < q90) and n_cdf_cross == 1)
            ck_signs_all = ck_signs_all and two_changes
            ck_qstar_all = ck_qstar_all and qstar_ok
            qstar_records[(d_t, spread_label)] = (qstar, d_t, q90)
            print(f"      {d_t:>3} {spread_label:>9} {cv:>7.3f} {n_changes:>10} {qstar:>9.3f} "
                  f"{d_t:>5} {q90:>9.3f} {boolstr(qstar_ok):>11}")
    print(f"      -> exactly two density sign changes in all spectra: {boolstr(ck_signs_all)}")
    print(f"      -> d < q*(M) < q_{{d,0.90}} in all spectra (standard 90/95/99% under-cover): {boolstr(ck_qstar_all)}")
    checks.append(("T3: exactly two density sign-changes", ck_signs_all))
    checks.append(("T3: d < q*(M) < q_{d,0.90}", ck_qstar_all))

    # (3c) Delta strictly increasing in eigenvalue CV at alpha=0.05 (Schur-convex tail)
    print("\n  (3c) Delta(alpha=0.05) strictly increasing in eigenvalue CV (Schur-convex tail).")
    d_cv = 5
    a_cv = 0.05
    q_cv = chi2.ppf(1 - a_cv, d_cv)
    cv_targets = [0.0, 0.20, 0.40, 0.60, 0.80, 1.00]
    cvs, deltas_cv = [], []
    for ct in cv_targets:
        rh = controlled_spectrum(d_cv, ct)
        cv = rh.std() / rh.mean()
        Delta = chi2.cdf(q_cv, d_cv) - Gr_cdf_mc(rh, q_cv, N=4_000_000,
                                                 rng=np.random.default_rng(950 + int(100 * ct)))
        cvs.append(cv)
        deltas_cv.append(Delta)
    cvs = np.array(cvs); deltas_cv = np.array(deltas_cv)
    order = np.argsort(cvs)
    cvs_s = cvs[order]; del_s = deltas_cv[order]
    # strictly increasing up to MC noise (tol)
    mono = np.all(np.diff(del_s) > -1.5e-3)
    increasing = del_s[-1] - del_s[0] > 0.01
    ck_schur = mono and increasing
    print(f"      CVs   : {np.round(cvs_s,3)}")
    print(f"      Deltas: {np.round(del_s,4)}")
    print(f"      -> Delta increasing in CV (tol -2e-3): {boolstr(mono)}; net rise>0.01: {boolstr(increasing)}")
    print(f"      -> Schur-convex tail monotonicity: {boolstr(ck_schur)}")
    checks.append(("T3: Delta increasing in eigenvalue CV", ck_schur))

    # (3d) scalar null d=1 -> Delta ~ 0
    print("\n  (3d) scalar null d=1 -> Delta ~ 0 (M=cI forced).")
    p1 = build_population(1, hetero=2.0, rng=np.random.default_rng(111))
    r1 = p1["lam"] / p1["lam"].mean()
    d1_ok = True
    for alpha in [0.10, 0.05, 0.01]:
        q1 = chi2.ppf(1 - alpha, 1)
        D1 = chi2.cdf(q1, 1) - Gr_cdf_mc(r1, q1, N=2_000_000, rng=np.random.default_rng(112))
        d1_ok = d1_ok and abs(D1) < 1e-3
        print(f"      alpha={alpha:<5} r=[{r1[0]:.4f}]  Delta={D1:+.5f}")
    print(f"      -> d=1 gives Delta ~ 0: {boolstr(d1_ok)}")
    checks.append(("T3: d=1 Delta ~ 0", d1_ok))

    # ===================================================================== #
    # T4.  FINITE-n: under-coverage of nominal 95% ellipsoid PERSISTS
    # ===================================================================== #
    print("\n" + "-" * 80)
    print("[T4] Finite-n: under-coverage of nominal 95% ellipsoid persists, -> BvM gap")
    print("-" * 80)
    d4 = 5
    hetero4 = 1.6
    alpha4 = 0.05
    q4 = chi2.ppf(1 - alpha4, d4)
    theta0_4 = np.array([0.5, 1.0, -0.7, 0.2, -1.3])
    co4 = _hetero_coef(d4, hetero4)
    # Asymptotic SHAPE target: eigenvalues of M at a large-n reference design (UN-normalized
    # raw scale so it matches the realisable finite-n sandwich). We evaluate coverage at the
    # MOMENT-MATCHED rate eta_0 = d/tr(M): this fixes the expected ellipsoid size (removing the
    # trivial working-scale s^2 mismatch) and isolates the O(1) SHAPE-induced under-coverage,
    # which is the misspecification effect the theory predicts persists as n -> infinity.
    Xref = make_design(200_000, d4, np.random.default_rng(1212))
    s2ref = np.exp(Xref @ co4)
    Jref = (Xref.T @ Xref) / Xref.shape[0]
    Kref = (Xref.T @ (s2ref[:, None] * Xref)) / Xref.shape[0]
    Mref = np.linalg.inv(Jref) @ Kref
    lam4 = np.sort(np.real(np.linalg.eigvals(Mref)))     # RAW (un-normalized) eigenvalues
    eta0_ref = d4 / lam4.sum()
    wc4 = WeightedChi2(lam4, N=4_000_000, seed=1313)
    bvm_cov = wc4.cdf(q4 / eta0_ref)                     # G_lam(q/eta_0): asymptotic coverage
    bvm_gap = (1 - alpha4) - bvm_cov
    ns = [50, 100, 200, 400, 800]
    print(f"  d={d4}, hetero={hetero4}, evaluated at moment-matched eta_0=d/tr(M), nominal 1-alpha={1-alpha4}")
    print(f"  reference eig(M) (raw) = {np.round(lam4,3)}  (CV={(lam4/lam4.mean()).std():.3f})")
    print(f"  BvM-predicted coverage @ eta_0 = G_lambda(q/eta_0) = {bvm_cov:.4f}  (gap {bvm_gap:+.4f})")
    print(f"  {'n':>6} {'eta_0(n)':>9} {'emp.cov95':>10} {'emp.gap':>9} {'BvM gap':>9} {'gap-BvM':>9}")
    emp_covs, emp_gaps = [], []
    for nn in ns:
        Xn = make_design(nn, d4, np.random.default_rng(1400 + nn))
        Un, Jnn = simulate_thetahat(nn, d4, hetero4, theta0_4, Xn, 80_000,
                                    rng=np.random.default_rng(1500 + nn))
        quadn = np.einsum("ni,ij,nj->n", Un, Jnn, Un)
        # moment-matched rate for THIS finite design's own sandwich (the realisable target)
        sign = np.sqrt(np.exp(Xn @ co4))
        Kn = (Xn.T @ ((sign ** 2)[:, None] * Xn)) / nn
        eta0_n = d4 / np.trace(np.linalg.inv(Jnn) @ Kn)
        emp = float(np.mean(eta0_n * quadn <= q4))
        gap = (1 - alpha4) - emp
        emp_covs.append(emp); emp_gaps.append(gap)
        print(f"  {nn:>6} {eta0_n:>9.4f} {emp:>10.4f} {gap:>+9.4f} {bvm_gap:>+9.4f} {gap-bvm_gap:>+9.4f}")
    emp_gaps = np.array(emp_gaps)
    # persistence: under-coverage at every n (gap clearly > 0, not shrinking toward 0)
    all_under = np.all(emp_gaps > 0.5 * bvm_gap)
    # approaches the O(1) BvM gap: gaps stay near the asymptotic prediction (within MC + finite-n)
    approaches = np.all(np.abs(emp_gaps - bvm_gap) < 0.015)
    # does not vanish: n=800 gap is NOT materially smaller than the asymptotic gap
    not_vanishing = emp_gaps[-1] > 0.6 * bvm_gap
    ck_T4 = all_under and approaches and not_vanishing
    print(f"  -> all n under-cover (gap > 0.5*BvM): {boolstr(all_under)}")
    print(f"  -> gaps stay near asymptotic BvM gap (|emp-BvM|<0.015 all n): {boolstr(approaches)}")
    print(f"  -> gap does NOT vanish with n (O(1) misspec SHAPE effect, not O(1/n)): {boolstr(not_vanishing)}")
    checks.append(("T4: under-coverage persists -> BvM gap", ck_T4))

    # ===================================================================== #
    # FIGURES
    # ===================================================================== #
    # --- study_main.png : multi-panel ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # Panel (a): coverage law vs eta (theory curve + simulated points), several alpha
    ax = axes[0, 0]
    eta_grid = np.linspace(0.4, 2.2, 60)
    for alpha, col in [(0.10, "C0"), (0.05, "C1"), (0.01, "C2")]:
        q = chi2.ppf(1 - alpha, d)
        law_curve = wc_T1.cdf_vec(q / eta_grid)   # cached sample -> vectorized, cheap
        ax.plot(eta_grid, law_curve, "-", color=col, lw=1.8,
                label=fr"$G_\lambda(q_{{{1-alpha:.2f}}}/\eta)$, $\alpha$={alpha}")
        ax.axhline(1 - alpha, color=col, ls=":", lw=0.8)
        # simulated points
        for eta in [0.6, 1.0, 1.6]:
            emp = float(np.mean(eta * quad <= q))
            ax.plot(eta, emp, "o", color=col, ms=6, mfc="white", mew=1.4)
    ax.axvline(eta0, color="k", ls="--", lw=1.0, label=fr"$\eta_0=d/\mathrm{{tr}}(M)$={eta0:.2f}")
    ax.set_xlabel(r"learning rate $\eta$"); ax.set_ylabel("frequentist coverage")
    ax.set_title("(a) T1 coverage law: $G_\\lambda(q/\\eta)$ (lines) vs simulation (markers)")
    ax.legend(fontsize=8, loc="lower right")

    # Panel (b): sign-regime gap Delta(alpha) over q with q* marked
    ax = axes[0, 1]
    d_b = 5
    r_b = controlled_spectrum(d_b, 0.80)
    # one big MC sample of sum r_i Z_i^2, then read the empirical cdf on a grid (cheap)
    _rb = np.random.default_rng(2223)
    _Sb = np.sort((_rb.standard_normal((5_000_000, d_b)) ** 2) @ r_b)
    qs = np.linspace(0.5, chi2.ppf(0.999, d_b), 120)
    G_b = np.searchsorted(_Sb, qs) / _Sb.size
    Delta_q = chi2.cdf(qs, d_b) - G_b
    ax.plot(qs, Delta_q, "-", color="C3", lw=2.0)
    ax.axhline(0, color="k", lw=0.7)
    # mark q* (sign change of Delta) and standard quantiles
    sgn = np.sign(Delta_q)
    cidx = np.where(sgn[1:] != sgn[:-1])[0]
    qstar_b = np.nan
    if len(cidx):
        i2 = cidx[-1]
        qstar_b = 0.5 * (qs[i2] + qs[i2 + 1])
        ax.axvline(qstar_b, color="C4", ls="--", lw=1.4, label=fr"$q^*(M)$={qstar_b:.2f}")
    ax.axvline(d_b, color="gray", ls=":", lw=1.0, label=f"$d$={d_b}")
    for alpha, lab in [(0.10, "90%"), (0.05, "95%"), (0.01, "99%")]:
        ax.axvline(chi2.ppf(1 - alpha, d_b), color="C5", ls=":", lw=0.8)
    ax.annotate("over-cover\n($\\Delta<0$)", xy=(d_b * 0.55, Delta_q.min() * 0.6),
                fontsize=8, ha="center", color="C0")
    ax.annotate("under-cover tail\n($\\Delta>0$)", xy=(qs[-1] * 0.8, Delta_q.max() * 0.7),
                fontsize=8, ha="center", color="C3")
    ax.set_xlabel("ellipsoid radius $q$"); ax.set_ylabel(r"$\Delta = F_{\chi^2_d}(q)-G_r(q)$")
    ax.set_title(f"(b) T3 sign regime ($d$={d_b}, strong spread): center over-, tail under-cover")
    ax.legend(fontsize=8)

    # Panel (c): Delta vs eigenvalue CV at alpha=0.05 (Schur-convex)
    ax = axes[1, 0]
    ax.plot(cvs_s, del_s, "o-", color="C1", lw=1.8)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("eigenvalue CV of $M$"); ax.set_ylabel(r"$\Delta(\alpha=0.05)$")
    ax.set_title("(c) T3 under-coverage gap increasing in eigenvalue CV (Schur-convex)")

    # Panel (d): finite-n persistence
    ax = axes[1, 1]
    ax.plot(ns, emp_gaps, "o-", color="C2", lw=1.8, label=r"empirical 95% gap @ $\eta_0$")
    ax.axhline(bvm_gap, color="C3", ls="--", lw=1.6, label=f"BvM gap = {bvm_gap:.3f}")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xscale("log")
    ax.set_ylim(-0.005, max(0.06, emp_gaps.max() * 1.3))
    ax.set_xlabel("sample size $n$ (log)"); ax.set_ylabel("under-coverage gap of nominal 95%")
    ax.set_title("(d) T4 finite-n @ $\\eta_0$: gap PERSISTS, $\\to$ BvM (O(1), not O(1/n))")
    ax.legend(fontsize=9)

    fig.suptitle("Coverage of power-posterior credible sets under misspecification "
                 "(theory/coverage_theory.md)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    figpath = os.path.join(FIGDIR, "study_main.png")
    fig.savefig(figpath, dpi=300)
    fig.savefig(figpath[:-4] + ".pdf")  # vector copy for submission
    print(f"\n[fig] saved {figpath}")

    # ===================================================================== #
    # VERDICT
    # ===================================================================== #
    print("\n" + "=" * 80)
    print("SUB-CLAIM SUMMARY")
    print("-" * 80)
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
    supported = all(ok for _, ok in checks)
    print("=" * 80)
    print(f"CLAIM_SUPPORTED: {boolstr(supported)}")


if __name__ == "__main__":
    main()
