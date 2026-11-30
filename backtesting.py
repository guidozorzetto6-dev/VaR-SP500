import numpy as np
import math
from pre_processing import returns
from parametric_VaR import normal_var

def xlogy(k, y): #return 0 when the log can't be calculated
    return 0.0 if k == 0 else k * math.log(y)

def christoffersen_test(I,a): #a confidence level and I sequence of exceptions (0,0,1,0,1,1...)
    I = np.asarray(I, dtype=int)
    n = len(I)          # number of observations
    x = int(np.sum(I))  # number of observed exceptions
    p = 1 - a           #prob of exception under H0
    pi_hat = x/n        #estimator of the prob of exceeding


    ll_0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll_b = xlogy(n - x, 1 - pi_hat) + xlogy(x, pi_hat)
    LR_uc = -2 * (ll_0 - ll_b)
    pval_uc  = math.erfc(math.sqrt(max(LR_uc, 0.0) / 2))

    # 1. build the (yesterday, today) pairs
    code = 2 * I[:-1] + I[1:]                                # yesterday = I[:-1], today = I[1:]
    # 2. compute n00 n01 n10 n11 (and check that they add up to the number of pairs)
    n00, n01, n10, n11 = np.bincount(code, minlength=4)      # codes 0,1,2,3 = 00,01,10,11

    if (n10 + n11 == 0) or (n00 + n01 == 0):
        # pi_11 or pi_01 undefined: no exceptions (or only exceptions) in the sample
        print("Independence cannot be computed: no transitions from one of the two states.")
        LR_ind = pval_ind = LR_cc = pval_cc = float("nan")
    else:
        pi_01 = n01 / (n00 + n01)
        pi_11 = n11 / (n10 + n11)
        pi = (n01 + n11) / (n - 1)

        ll_0i = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)               # H0
        ll_1i = (xlogy(n00, 1 - pi_01) + xlogy(n01, pi_01)
                 + xlogy(n10, 1 - pi_11) + xlogy(n11, pi_11))                 # H1
        LR_ind = -2 * (ll_0i - ll_1i)
        pval_ind = math.erfc(math.sqrt(max(LR_ind, 0.0) / 2))

        # ---------- 3. Conditional coverage ----------
        LR_cc = LR_uc + LR_ind
        pval_cc = math.exp(-max(LR_cc, 0.0) / 2)                   # chi2 with 2 degrees of freedom

    return {"n": n, "violations": x, "expected": p * n,
            "LR_uc": LR_uc, "pval_uc": pval_uc,
            "LR_ind": LR_ind, "pval_ind": pval_ind,
            "LR_cc": LR_cc, "pval_cc": pval_cc}

# Berkowitz approach
def estimate_ar1(z):

    z = np.asarray(z, dtype=float)
    z_yesterday = z[:-1]                               # step 1: (yesterday, today) pairs, of length T-1
    z_today = z[1:]
    rho = np.cov(z_yesterday, z_today, ddof=1)[0, 1] / np.var(z_yesterday, ddof=1)   # step 2: estimates
    c = z_today.mean() - rho * z_yesterday.mean()
    residuals = z_today - c - rho * z_yesterday
    sigma2 = np.mean(residuals ** 2)
    return c, rho, sigma2

def berkowitz_conditional(z):
    z = np.asarray(z, dtype=float)
    z_today = z[1:]
    n = len(z_today)                                  # T - 1 pairs
    c, rho, sigma2 = estimate_ar1(z)

    L0 = -n / 2 * math.log(2 * math.pi) - 0.5 * np.sum(z_today ** 2)            # H0: z i.i.d. N(0,1)
    L1 = -n / 2 * (math.log(2 * math.pi) + math.log(sigma2) + 1)               # H1: estimated AR(1)
    LR = max(-2 * (L0 - L1), 0.0)

    pval = math.erfc(math.sqrt(LR / 2)) + math.sqrt(2 * LR / math.pi) * math.exp(-LR / 2)
    return {"c": c, "rho": rho, "sigma2": sigma2, "L0": L0, "L1": L1, "LR": LR, "pval": pval}

def results_table(cf, bk):
    """Christoffersen (cf) and Berkowitz (bk) results as a readable table."""
    rows = [
        ("Christoffersen: unconditional coverage", cf["LR_uc"], cf["pval_uc"]),
        ("Christoffersen: independence",           cf["LR_ind"], cf["pval_ind"]),
        ("Christoffersen: conditional coverage",   cf["LR_cc"], cf["pval_cc"]),
        (f"Berkowitz (AR(1): rho = {bk['rho']:.2f}, sigma2 = {bk['sigma2']:.2f})", bk["LR"], bk["pval"]),
    ]
    w = max(len(name) for name, _, _ in rows)
    lines = [f"{'Test':<{w}}  {'LR stat':>8}  {'p-value':>8}", "-" * (w + 20)]
    lines += [f"{name:<{w}}  {lr:>8.2f}  {p:>8.1e}" for name, lr, p in rows]
    return "\n".join(lines)

#compute the 0/1 exceedance series and the standardised returns
#For each day t, starting from the 501st:
#take the previous 500 returns (days t − 500 … t − 1);
#compute mean and variance over those days;
#compute the VaR (a positive loss);
#compare it with the realised return of day t: if returns[t] < -VaR, put 1 in I, otherwise 0.
if __name__ == "__main__":
    N=len(returns)
    W = 500
    a  = 0.99
    I = np.zeros(N - W)
    z = np.zeros(N - W)                                   # before the loop, next to I
    for t in range(W, N):
        window = returns[t-W : t]
        m = window.mean()
        v = window.var(ddof=1)
        VaR_t = normal_var(a, 1, m, v)
        if returns[t] < -VaR_t:
            I[t - W] = 1
        z[t - W] = (returns[t] - m) / np.sqrt(v)          # standardised return

    # Christoffersen: unconditional coverage, independence, conditional coverage
    cf = christoffersen_test(I, a)
    # Berkowitz: test on the whole z series
    bk = berkowitz_conditional(z)

    print(f"Backtest: normal VaR {a:.0%}, 1 day, {W}-day rolling window\n")
    print(f"Days tested:          {cf['n']}")
    print(f"Observed exceptions:  {cf['violations']} ({cf['violations'] / cf['n']:.2%})")
    print(f"Expected exceptions:  {cf['expected']:.1f} ({1 - a:.2%})\n")
    print(results_table(cf, bk))
