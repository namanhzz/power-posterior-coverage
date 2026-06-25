"""
coverage_realdata.py
====================
Real-data illustration that the NOMINAL power-posterior (Gibbs) credible ellipsoid
UNDER-COVERS on a genuinely misspecified real dataset -- demonstrated WITHOUT
knowing the truth, via the PAIRS (rows) BOOTSTRAP, which consistently estimates the
sandwich sampling law J^{-1} K J^{-1} of the M-estimator.

Theory: theory/coverage_theory.md.
  cov(eta;alpha) = G_lambda(q_{d,1-alpha}/eta),  lambda = eig(M),  M = J^{-1}K.
  At eta=1 (ordinary Bayes / Gibbs at unit rate) the nominal level-(1-alpha) credible
  ellipsoid {theta : n(theta-thetahat)^T J (theta-thetahat) <= q_{d,1-alpha}} has true
  frequentist coverage G_lambda(q_{d,1-alpha}); when M != cI this is < 1-alpha.

Dataset choice (HONEST NOTE). The prompt prefers statsmodels `ccard`
(AVGEXP ~ AGE+INCOME+INCOMESQ+OWNRENT). We DID fit ccard: its sandwich mismatch is
in fact extreme (eig(M_hat) spread ~39:1), BUT its omnibus heteroskedasticity tests
are NOT significant at 5% (Breusch-Pagan p~=0.12, White p~=0.28) -- with n=72 the
formal test lacks power, and the large eig-spread is partly INCOME/INCOMESQ
ill-conditioning rather than clean variance heteroskedasticity. So, as the prompt
permits ("fallback to another bundled dataset and SAY SO"), the headline
demonstration uses the canonical significantly-heteroskedastic bundled dataset
`engel` (foodexp ~ income): BP p ~ 1e-25, White p ~ 1e-40, n=235, eig(M_hat) ~ 24:1.
ccard's full diagnostics are still printed for transparency.

On either dataset the homoskedastic Gaussian linear (OLS) working model is
misspecified: K (robust meat) != J (Hessian), so M = J^{-1}K has spread eigenvalues
and the nominal credible ellipsoid under-covers.

Steps:
  - Fit OLS (the working-model M-estimator).
  - J  = X'X/n / sigma^2-hat   (model/Hessian information, homoskedastic working model)
    K  = (1/n) sum x_i x_i' e_i^2 / sigma^4-hat   (heteroskedasticity-robust meat)
    M_hat = J^{-1} K, eigenvalues lambda, eigenvalue spread; Breusch-Pagan +
    Goldfeld-Quandt tests confirm misspecification (heteroskedasticity).
  - Closed-form predicted coverage of nominal 90/95/99% ellipsoid at eta=1 and eta_0:
        cov = G_lambda(q_{d,1-alpha} / eta).
  - EMPIRICAL: pairs-bootstrap rows B times, refit thetahat each time, measure the
    fraction of bootstrap thetahat inside the ORIGINAL nominal credible ellipsoid;
    this estimates the true coverage and should sit BELOW nominal, near G_lambda.

Seed: rng = numpy.random.default_rng(0).  matplotlib Agg.  Figures -> sims/figs/.
Ends with exactly 'CLAIM_SUPPORTED: True' or 'CLAIM_SUPPORTED: False'.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_goldfeldquandt

SEED = 0
rng = np.random.default_rng(SEED)

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(FIGDIR, exist_ok=True)


def Gr_cdf_mc(weights, x, N=4_000_000, rng=None):
    """Monte-Carlo weighted-chi2 cdf  P(sum w_i Z_i^2 <= x) (Imhof law by MC)."""
    if rng is None:
        rng = np.random.default_rng(12345)
    w = np.asarray(weights, float)
    Z2 = rng.standard_normal((N, len(w))) ** 2
    return float(np.mean(Z2 @ w <= x))


def coverage_law(eta, lam, alpha, N=4_000_000, rng=None):
    d = len(lam)
    q = chi2.ppf(1 - alpha, d)
    return Gr_cdf_mc(lam, q / eta, N=N, rng=rng)


def boolstr(b):
    return "True" if b else "False"


def load_ccard():
    ds = sm.datasets.ccard.load_pandas()
    df = ds.data
    y = df["AVGEXP"].to_numpy(float)
    Xcols = ["AGE", "INCOME", "INCOMESQ", "OWNRENT"]
    X = sm.add_constant(df[Xcols].to_numpy(float))
    return X, y, ["const"] + Xcols, "statsmodels ccard (AVGEXP~AGE+INCOME+INCOMESQ+OWNRENT)"


def load_engel():
    ds = sm.datasets.engel.load_pandas()
    df = ds.data
    y = df["foodexp"].to_numpy(float)
    X = sm.add_constant(df[["income"]].to_numpy(float))
    return X, y, ["const", "income"], "statsmodels engel (foodexp~income)"


def quick_diag(X, y):
    """Return (BP_p, White_p, eigCV, max/min) for a dataset (transparency print)."""
    n, d = X.shape
    ols = sm.OLS(y, X).fit()
    e = ols.resid
    s2 = np.sum(e ** 2) / (n - d)
    bp = het_breuschpagan(e, X)
    try:
        from statsmodels.stats.diagnostic import het_white
        w = het_white(e, X)
        wp = w[1]
    except Exception:
        wp = np.nan
    XtX = X.T @ X
    M = np.linalg.inv((XtX / n) / s2) @ ((X.T @ ((e ** 2)[:, None] * X)) / n / s2 ** 2)
    lam = np.sort(np.real(np.linalg.eigvals(M)))
    return bp[1], wp, lam.std() / lam.mean(), lam.max() / lam.min()


def main():
    print("=" * 80)
    print("REAL-DATA COVERAGE: nominal power-posterior credible ellipsoid under-covers")
    print("Pairs-bootstrap arbiter of the sandwich sampling law (theory/coverage_theory.md)")
    print("=" * 80)
    checks = []

    # --- transparency: show why we do NOT headline on ccard ---
    print("\n  [dataset selection] ccard (preferred) diagnostics vs engel (used):")
    try:
        Xc, yc, _, _ = load_ccard()
        bpc, wc, cvc, rc = quick_diag(Xc, yc)
        print(f"    ccard : n={Xc.shape[0]} d={Xc.shape[1]}  BP_p={bpc:.3e}  White_p={wc:.3e}"
              f"  eigCV={cvc:.3f}  max/min={rc:.1f}")
        print("            -> heteroskedasticity NOT significant at 5% (n=72 low power); "
              "eig-spread partly INCOME/INCOMESQ ill-conditioning.")
    except Exception as e:
        print(f"    ccard unavailable ({e}).")
    Xe, ye, _, _ = load_engel()
    bpe, we, cve, re_ = quick_diag(Xe, ye)
    print(f"    engel : n={Xe.shape[0]} d={Xe.shape[1]}  BP_p={bpe:.3e}  White_p={we:.3e}"
          f"  eigCV={cve:.3f}  max/min={re_:.1f}")
    print("            -> heteroskedasticity STRONGLY significant; chosen for the headline (SAID SO).")

    X, y, names, label = load_engel()
    fellback = True
    n, d = X.shape
    print(f"\n  dataset : {label}  [chosen over ccard; see note above]")
    print(f"  n = {n}, d = {d} (params incl. intercept): {names}")

    # ----- OLS fit (the working-model M-estimator) -----
    ols = sm.OLS(y, X).fit()
    theta_hat = ols.params
    resid = ols.resid
    sigma2_hat = np.sum(resid ** 2) / (n - d)          # unbiased OLS variance
    print(f"\n  OLS coefficients thetahat = {np.round(theta_hat, 4)}")
    print(f"  sigma^2-hat = {sigma2_hat:.4f}")

    # ----- Sandwich pieces J, K, M = J^{-1}K -----
    # Working homoskedastic Gaussian loss l_i(theta) = (1/2 sigma^2)(y_i - x_i'theta)^2.
    #   J = E[-Hessian]   = (1/sigma^2) E[x x']         -> Jhat = (X'X/n)/sigma2_hat
    #   K = Cov(score)    = (1/sigma^4) E[e^2 x x']     -> Khat = (1/n sum x x' e^2)/sigma2_hat^2
    XtX_n = (X.T @ X) / n
    Jhat = XtX_n / sigma2_hat
    meat = (X.T @ (resid[:, None] ** 2 * X)) / n        # (1/n) sum x x' e^2
    Khat = meat / (sigma2_hat ** 2)
    Jinv = np.linalg.inv(Jhat)
    Mhat = Jinv @ Khat
    lam = np.sort(np.real(np.linalg.eigvals(Mhat)))
    lam = np.clip(lam, 1e-12, None)
    lam_cv = lam.std() / lam.mean()
    eta0 = d / lam.sum()                                # moment-matched rate 1/lambdabar
    print(f"\n  eig(M_hat) = {np.round(lam, 4)}")
    print(f"  eigenvalue spread: max/min = {lam.max()/lam.min():.2f}, CV = {lam_cv:.3f}, lambdabar = {lam.mean():.4f}")
    print(f"  moment-matched eta_0 = d/tr(M) = {eta0:.4f}")

    # ----- Heteroskedasticity tests (confirm misspecification) -----
    bp_stat, bp_p, bp_f, bp_fp = het_breuschpagan(resid, X)
    gq_stat, gq_p, _ = het_goldfeldquandt(y, X, alternative="two-sided")
    print(f"\n  Breusch-Pagan:   LM stat = {bp_stat:.3f}, p = {bp_p:.3e}")
    print(f"  Goldfeld-Quandt: F stat  = {gq_stat:.3f}, p = {gq_p:.3e}")
    hetero_confirmed = (bp_p < 0.05) or (gq_p < 0.05)
    print(f"  -> heteroskedasticity (misspecification) confirmed at 5%: {boolstr(hetero_confirmed)}")
    misspec_spread = lam_cv > 0.05
    print(f"  -> eig(M_hat) genuinely spread (CV>0.05, M != cI): {boolstr(misspec_spread)}")
    checks.append(("misspecification confirmed (heterosk. + eig spread)", hetero_confirmed and misspec_spread))

    # ----- Closed-form predicted coverage of nominal ellipsoids -----
    levels = [0.90, 0.95, 0.99]
    print("\n  Predicted coverage of NOMINAL credible ellipsoid: cov = G_lambda(q_{d,1-a}/eta)")
    print(f"  {'level':>6} {'alpha':>6} {'q':>8} {'pred@eta=1':>11} {'pred@eta_0':>11}")
    pred_eta1, pred_eta0 = {}, {}
    for L in levels:
        alpha = 1 - L
        q = chi2.ppf(L, d)
        p1 = coverage_law(1.0, lam, alpha, N=4_000_000, rng=np.random.default_rng(int(1000 * L)))
        p0 = coverage_law(eta0, lam, alpha, N=4_000_000, rng=np.random.default_rng(int(2000 * L)))
        pred_eta1[L] = p1
        pred_eta0[L] = p0
        print(f"  {L:>6.2f} {alpha:>6.2f} {q:>8.3f} {p1:>11.4f} {p0:>11.4f}")
    undercover_pred = all(pred_eta1[L] < L - 0.01 for L in levels)
    print(f"  -> nominal ellipsoid PREDICTED to under-cover at eta=1 (all levels): {boolstr(undercover_pred)}")
    checks.append(("predicted under-coverage at eta=1", undercover_pred))

    # ----- Pairs (rows) bootstrap: empirical coverage of the ORIGINAL ellipsoid -----
    # The original nominal ellipsoid is E = {theta : n(theta-thetahat)' Jhat (theta-thetahat) <= q}.
    # Equivalently (theta-thetahat)' (X'X/sigma2_hat) (theta-thetahat) <= q.
    # We resample rows with replacement, refit OLS -> thetahat_b, and test membership in E
    # built from the ORIGINAL fit. The pairs bootstrap consistently estimates the sandwich
    # sampling law of thetahat, so the inclusion frequency estimates TRUE coverage.
    B = 4000
    A = (X.T @ X) / sigma2_hat            # so that quad = (db)' A (db) = n (db)' Jhat (db)
    print(f"\n  Pairs bootstrap: B = {B} row-resamples, refit OLS, test membership in original ellipsoid.")
    boot_theta = np.empty((B, d))
    idx_all = np.arange(n)
    b = 0
    fail = 0
    while b < B:
        idx = rng.choice(idx_all, size=n, replace=True)
        Xb = X[idx]; yb = y[idx]
        XtXb = Xb.T @ Xb
        try:
            tb = np.linalg.solve(XtXb, Xb.T @ yb)
        except np.linalg.LinAlgError:
            fail += 1
            continue
        boot_theta[b] = tb
        b += 1
    dtheta = boot_theta - theta_hat[None, :]
    quad = np.einsum("ni,ij,nj->n", dtheta, A, dtheta)   # = n (db)'Jhat(db)
    print(f"  (bootstrap singular-design rejects: {fail})")
    print(f"\n  EMPIRICAL coverage (pairs bootstrap) vs PREDICTED G_lambda, nominal ellipsoid (eta=1):")
    print(f"  {'level':>6} {'q':>8} {'emp.cov':>9} {'pred G_lam':>11} {'|emp-pred|':>11} {'under?':>7}")
    emp_cov = {}
    close_all = True
    under_all = True
    for L in levels:
        q = chi2.ppf(L, d)
        emp = float(np.mean(quad <= q))
        emp_cov[L] = emp
        diff = abs(emp - pred_eta1[L])
        is_under = emp < L - 0.01
        close_all = close_all and (diff < 0.05)
        under_all = under_all and is_under
        print(f"  {L:>6.2f} {q:>8.3f} {emp:>9.4f} {pred_eta1[L]:>11.4f} {diff:>11.4f} {boolstr(is_under):>7}")
    print(f"  -> bootstrap empirical coverage BELOW nominal at all levels: {boolstr(under_all)}")
    print(f"  -> bootstrap close to G_lambda prediction (|diff|<0.05 all levels): {boolstr(close_all)}")
    checks.append(("bootstrap under-covers (below nominal)", under_all))
    checks.append(("bootstrap matches G_lambda prediction", close_all))

    # ----- Figure: predicted vs bootstrap-empirical coverage across levels -----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    Ls = np.array(levels)
    ax.plot(Ls, Ls, "k--", lw=1.2, label="nominal (target)")
    ax.plot(Ls, [pred_eta1[L] for L in levels], "o-", color="C1", lw=1.8,
            label=r"predicted $G_\lambda(q)$, $\eta=1$")
    ax.plot(Ls, [emp_cov[L] for L in levels], "s-", color="C2", lw=1.8,
            label="pairs-bootstrap empirical")
    ax.plot(Ls, [pred_eta0[L] for L in levels], "^:", color="C4", lw=1.4,
            label=r"predicted, $\eta_0=d/\mathrm{tr}(M)$")
    for L in levels:
        ax.annotate(f"{emp_cov[L]:.2f}", (L, emp_cov[L]), textcoords="offset points",
                    xytext=(4, -12), fontsize=8, color="C2")
    ax.set_xlabel("nominal level $1-\\alpha$")
    ax.set_ylabel("true coverage")
    ax.set_title(f"Under-coverage of nominal credible ellipsoid\n{label}", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xticks(levels)
    ax.grid(alpha=0.25)

    ax = axes[1]
    # eigenvalue spectrum of M_hat (= 1 under correct spec)
    ax.bar(np.arange(1, d + 1), lam, color="C0", alpha=0.8)
    ax.axhline(1.0, color="C3", ls="--", lw=1.4, label="$\\lambda=1$ (correct spec, $M=cI$)")
    ax.axhline(lam.mean(), color="k", ls=":", lw=1.0, label=f"$\\bar\\lambda$={lam.mean():.2f}")
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("eig$(M_{hat})$")
    ax.set_title(f"Sandwich mismatch spectrum (CV={lam_cv:.2f}, BP $p$={bp_p:.1e})", fontsize=9)
    ax.legend(fontsize=8)

    fig.tight_layout()
    figpath = os.path.join(FIGDIR, "realdata.png")
    fig.savefig(figpath, dpi=300)
    fig.savefig(figpath[:-4] + ".pdf")  # vector copy for submission
    print(f"\n[fig] saved {figpath}")

    # ----- Verdict -----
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
