# Statistical tests to backtest a VaR model: Christoffersen and Berkowitz.
# This module only contains the formulas; comparison.py runs them on every model.
import numpy as np
import math


def xlogy(k, y):
    """k * log(y), with 0 when k = 0 (so that log(0) is never evaluated)."""
    return 0.0 if k == 0 else k * math.log(y)


def christoffersen_test(I, a):
    """Unconditional coverage, independence and conditional coverage tests.
    I: sequence of exceptions (0, 0, 1, 0, 1, 1, ...); a: VaR confidence level."""
    I = np.asarray(I, dtype=int)
    n = len(I)          # number of observations
    x = int(np.sum(I))  # number of observed exceptions
    p = 1 - a           # probability of an exception under H0
    pi_hat = x / n      # estimated probability of an exception

    # ---------- 1. Unconditional coverage ----------
    ll_0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll_b = xlogy(n - x, 1 - pi_hat) + xlogy(x, pi_hat)
    LR_uc = -2 * (ll_0 - ll_b)
    pval_uc = math.erfc(math.sqrt(max(LR_uc, 0.0) / 2))       # chi2 with 1 degree of freedom

    # ---------- 2. Independence (first-order Markov chain) ----------
    code = 2 * I[:-1] + I[1:]                                 # (yesterday, today) pairs
    n00, n01, n10, n11 = np.bincount(code, minlength=4)       # codes 0,1,2,3 = 00,01,10,11

    if (n10 + n11 == 0) or (n00 + n01 == 0):
        # pi_11 or pi_01 undefined: no exceptions (or only exceptions) in the sample
        LR_ind = pval_ind = LR_cc = pval_cc = float("nan")
    else:
        pi_01 = n01 / (n00 + n01)
        pi_11 = n11 / (n10 + n11)
        pi = (n01 + n11) / (n - 1)

        ll_0i = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)               # H0
        ll_1i = (xlogy(n00, 1 - pi_01) + xlogy(n01, pi_01)
                 + xlogy(n10, 1 - pi_11) + xlogy(n11, pi_11))                 # H1
        LR_ind = -2 * (ll_0i - ll_1i)
        pval_ind = math.erfc(math.sqrt(max(LR_ind, 0.0) / 2))                 # chi2 with 1 d.f.

        # ---------- 3. Conditional coverage ----------
        LR_cc = LR_uc + LR_ind
        pval_cc = math.exp(-max(LR_cc, 0.0) / 2)                              # chi2 with 2 d.f.

    return {"n": n, "violations": x, "expected": p * n,
            "LR_uc": LR_uc, "pval_uc": pval_uc,
            "LR_ind": LR_ind, "pval_ind": pval_ind,
            "LR_cc": LR_cc, "pval_cc": pval_cc}


def estimate_ar1(z):
    """OLS estimate of z_t = c + rho * z_{t-1} + e_t; returns c, rho and the residual variance."""
    z = np.asarray(z, dtype=float)
    z_yesterday = z[:-1]
    z_today = z[1:]
    rho = np.cov(z_yesterday, z_today, ddof=1)[0, 1] / np.var(z_yesterday, ddof=1)
    c = z_today.mean() - rho * z_yesterday.mean()
    residuals = z_today - c - rho * z_yesterday
    sigma2 = np.mean(residuals ** 2)
    return c, rho, sigma2


def berkowitz_conditional(z):
    """Berkowitz test: H0 z_t i.i.d. N(0,1) against an AR(1) with free mean and variance."""
    z = np.asarray(z, dtype=float)
    z_today = z[1:]
    n = len(z_today)                                  # T - 1 pairs
    c, rho, sigma2 = estimate_ar1(z)

    L0 = -n / 2 * math.log(2 * math.pi) - 0.5 * np.sum(z_today ** 2)            # H0: z i.i.d. N(0,1)
    L1 = -n / 2 * (math.log(2 * math.pi) + math.log(sigma2) + 1)               # H1: estimated AR(1)
    LR = max(-2 * (L0 - L1), 0.0)

    pval = math.erfc(math.sqrt(LR / 2)) + math.sqrt(2 * LR / math.pi) * math.exp(-LR / 2)   # chi2 with 3 d.f.
    return {"c": c, "rho": rho, "sigma2": sigma2, "L0": L0, "L1": L1, "LR": LR, "pval": pval}

