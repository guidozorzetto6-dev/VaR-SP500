import numpy as np
from statistics import NormalDist
from pre_processing import returns, tlt_returns, r_p, w
from parametric_VaR import normal_var, normal_cvar, m


# ---------------------------------------------------------------------------
# EWMA (RiskMetrics) variance
# ---------------------------------------------------------------------------
def ewma(r, a=0.99, T=1, m=0.0, lam=0.94, sigma2_0=None):
    """sigma2[t] and normal VaR[t] for t = 0..n; index n is the forecast for tomorrow."""
    n = len(r)
    sigma2 = np.empty(n + 1)
    var = np.empty(n + 1)
    z = NormalDist().inv_cdf(a)        # quantile computed only once

    # initial value: variance of the first 30 days
    sigma2[0] = np.var(r[:30], ddof=1) if sigma2_0 is None else sigma2_0
    var[0] = z * np.sqrt(T * sigma2[0]) - T * m
    for i in range(1, n + 1):
        sigma2[i] = lam * sigma2[i-1] + (1 - lam) * r[i-1]**2
        var[i] = z * np.sqrt(T * sigma2[i]) - T * m
    return sigma2, var

sigma2, var_ewma = ewma(r_p, 0.99, 1, m)
vol = np.sqrt(sigma2)              # daily portfolio volatility (last value = tomorrow)
v_ewma = sigma2[-1]                # variance for tomorrow

if __name__ == "__main__":
    print(f"EWMA vol (tomorrow): {vol[-1] * 100:.2f}%")
    print(f"Normal VaR 99% 1d (EWMA): {var_ewma[-1] * 100:.2f}%")
    print(f"Normal ES 99% 1d (EWMA):  {normal_cvar(0.99, 1, m, v_ewma) * 100:.2f}%")


# ---------------------------------------------------------------------------
# DCC-GARCH(1,1)
# The log-likelihoods are vectorised: each call evaluates all the points of a
# parameter grid at once (a single loop over time, numpy arrays over the parameters).
# ---------------------------------------------------------------------------
def grid_search(loglik, x_range, y_range, n=30, zooms=3):
    """Maximise loglik(x, y) over x > 0, y >= 0, x + y < 1 with progressively finer grids."""
    (x_lo, x_hi), (y_lo, y_hi) = x_range, y_range
    for _ in range(zooms + 1):
        xs, ys = np.linspace(x_lo, x_hi, n), np.linspace(y_lo, y_hi, n)
        X, Y = np.meshgrid(xs, ys)
        ok = (X > 0) & (Y >= 0) & (X + Y < 0.9999)          # stationarity
        ll = np.full(X.shape, -np.inf)
        ll[ok] = loglik(X[ok], Y[ok])
        i = np.argmax(ll)
        x_best, y_best = X.flat[i], Y.flat[i]
        dx, dy = xs[1] - xs[0], ys[1] - ys[0]
        # zoom: new grid around the maximum
        x_lo, x_hi = max(x_best - dx, 1e-6), x_best + dx
        y_lo, y_hi = max(y_best - dy, 0.0), min(y_best + dy, 0.9999)
    return x_best, y_best, ll.flat[i]


r1, r2 = returns, tlt_returns      # aligned returns: S&P 500 and TLT


# --- Step 1: univariate GARCH(1,1) volatilities ---
def garch_loglik(r, omega, alpha, beta):
    """Gaussian log-likelihood of a GARCH(1,1); omega, alpha, beta can be arrays."""
    s2 = np.full(np.shape(alpha), np.var(r, ddof=1))        # sigma2_0 = sample variance
    ll = np.zeros(np.shape(alpha))
    for t in range(len(r)):
        ll -= 0.5 * (np.log(2 * np.pi) + np.log(s2) + r[t]**2 / s2)
        s2 = omega + alpha * r[t]**2 + beta * s2
    return ll

def garch_filter(r, omega, alpha, beta, sigma2_0=None):
    """sigma2[t] for t = 0..n; sigma2[n] is the forecast for tomorrow."""
    s2 = np.empty(len(r) + 1)
    s2[0] = np.var(r, ddof=1) if sigma2_0 is None else sigma2_0
    for t in range(len(r)):
        s2[t + 1] = omega + alpha * r[t]**2 + beta * s2[t]
    return s2

def fit_garch(r):
    """MLE of (omega, alpha, beta) with variance targeting: omega = var(r) * (1 - alpha - beta)."""
    v = np.var(r, ddof=1)
    alpha, beta, ll = grid_search(lambda al, be: garch_loglik(r, v * (1 - al - be), al, be),
                                  (0.005, 0.30), (0.50, 0.995))
    return v * (1 - alpha - beta), alpha, beta, ll

omega1, alpha1, beta1, ll1 = fit_garch(r1)
omega2, alpha2, beta2, ll2 = fit_garch(r2)
sigma2_1 = garch_filter(r1, omega1, alpha1, beta1)          # length n + 1
sigma2_2 = garch_filter(r2, omega2, alpha2, beta2)
vol1, vol2 = np.sqrt(sigma2_1), np.sqrt(sigma2_2)


# --- Step 2: standardised residuals ---
eps1 = r1 / vol1[:-1]
eps2 = r2 / vol2[:-1]

# --- Step 3: long-run target Qbar (in the bivariate case only rho_bar is needed) ---
rho_bar = np.corrcoef(eps1, eps2)[0, 1]


# --- Step 4: dynamic correlation for given (a, b) ---
def dcc_loglik(e1, e2, rho_bar, a, b):
    """Log-likelihood of the correlation component; a, b can be arrays."""
    c = 1 - a - b
    q11 = np.ones(np.shape(a))                              # Q_0 = Qbar
    q22 = np.ones(np.shape(a))
    q12 = np.full(np.shape(a), rho_bar)
    ll = np.zeros(np.shape(a))
    for t in range(len(e1)):
        rho = q12 / np.sqrt(q11 * q22)                      # normalise Q_t into R_t
        ll -= 0.5 * (np.log(1 - rho**2)
                     + (e1[t]**2 + e2[t]**2 - 2 * rho * e1[t] * e2[t]) / (1 - rho**2)
                     - e1[t]**2 - e2[t]**2)
        # recursion: Q_{t+1} uses the residuals of day t
        q11 = c + a * e1[t]**2 + b * q11
        q22 = c + a * e2[t]**2 + b * q22
        q12 = c * rho_bar + a * e1[t] * e2[t] + b * q12
    return ll

def dcc_filter(e1, e2, rho_bar, a, b):
    """rho[t] for t = 0..n; rho[n] is the forecast for tomorrow."""
    c = 1 - a - b
    q11, q22, q12 = 1.0, 1.0, rho_bar                       # Q_0 = Qbar
    rho = np.empty(len(e1) + 1)
    for t in range(len(e1) + 1):
        rho[t] = q12 / np.sqrt(q11 * q22)
        if t < len(e1):
            q11 = c + a * e1[t]**2 + b * q11
            q22 = c + a * e2[t]**2 + b * q22
            q12 = c * rho_bar + a * e1[t] * e2[t] + b * q12
    return rho


# --- Step 5: MLE of (a, b) ---
a_dcc, b_dcc, ll_dcc = grid_search(lambda a, b: dcc_loglik(eps1, eps2, rho_bar, a, b),
                                   (0.001, 0.20), (0.50, 0.999))
rho = dcc_filter(eps1, eps2, rho_bar, a_dcc, b_dcc)


# --- Step 6: from the correlation to the portfolio VaR ---
# sigma2_p[t] = w1^2*sigma2_1[t] + w2^2*sigma2_2[t] + 2*w1*w2*rho[t]*sigma1[t]*sigma2[t]
w1, w2 = w
sigma2_p = w1**2 * sigma2_1 + w2**2 * sigma2_2 + 2 * w1 * w2 * rho * vol1 * vol2
conf = 0.99
var_dcc = normal_var(conf, 1, m, sigma2_p)                  # var_dcc[t]: forecast for day t
cvar_dcc = normal_cvar(conf, 1, m, sigma2_p)


# Out-of-sample backtest with periodic re-estimation (rolling window of W days):
# every `step` days all parameters are re-estimated on r[t-W:t], then the variance
# is forecast for days t..t+step-1 without using future data.
# With step >= N - W the parameters are estimated only once (fixed parameters).
def dcc_forecast(t, t_end, W):
    """Fit on [t-W, t), filter up to t_end; portfolio sigma2 and mean for days t..t_end-1."""
    x1, x2 = r1[t - W:t_end], r2[t - W:t_end]                # window + block to forecast
    om1, al1, be1, _ = fit_garch(r1[t - W:t])
    om2, al2, be2, _ = fit_garch(r2[t - W:t])
    # filter with fixed parameters; sigma2_0 = window variance (no look-ahead)
    s2_1 = garch_filter(x1, om1, al1, be1, sigma2_0=np.var(r1[t - W:t], ddof=1))[:-1]
    s2_2 = garch_filter(x2, om2, al2, be2, sigma2_0=np.var(r2[t - W:t], ddof=1))[:-1]
    e1, e2 = x1 / np.sqrt(s2_1), x2 / np.sqrt(s2_2)
    rb = np.corrcoef(e1[:W], e2[:W])[0, 1]
    a, b, _ = grid_search(lambda a, b: dcc_loglik(e1[:W], e2[:W], rb, a, b),
                          (0.001, 0.20), (0.50, 0.999))
    rh = dcc_filter(e1, e2, rb, a, b)[:-1]
    s2p = w1**2 * s2_1 + w2**2 * s2_2 + 2 * w1 * w2 * rh * np.sqrt(s2_1 * s2_2)
    return s2p[W:], r_p[t - W:t].mean(), (al1, be1, al2, be2, a, b, rb)

def dcc_backtest(W, step):
    """Forecast portfolio mean and variance for days W..N-1, and the parameters of every fit."""
    N = len(r_p)
    s2_p_oos, m_oos, fits = np.empty(N - W), np.empty(N - W), []
    for t in range(W, N, step):
        t_end = min(t + step, N)
        s2p, m_t, par = dcc_forecast(t, t_end, W)
        s2_p_oos[t - W:t_end - W] = s2p
        m_oos[t - W:t_end - W] = m_t
        fits.append((t, *par))
    return m_oos, s2_p_oos, fits


if __name__ == "__main__":
    print("\nDCC-GARCH")
    print(f"GARCH S&P 500: omega = {omega1:.2e}, alpha = {alpha1:.4f}, beta = {beta1:.4f}")
    print(f"GARCH TLT:     omega = {omega2:.2e}, alpha = {alpha2:.4f}, beta = {beta2:.4f}")
    print(f"DCC:           a = {a_dcc:.4f}, b = {b_dcc:.4f}, rho_bar = {rho_bar:.3f}")
    print(f"Correlation (tomorrow): {rho[-1]:.3f}")
    print(f"Portfolio vol (tomorrow): {np.sqrt(sigma2_p[-1]) * 100:.2f}%")
    print(f"Normal VaR {conf:.0%} 1d (DCC): {var_dcc[-1] * 100:.2f}%")
    print(f"Normal ES {conf:.0%} 1d (DCC):  {cvar_dcc[-1] * 100:.2f}%\n")

    # How the parameters change when they are re-estimated on a rolling window
    # (the backtest of these forecasts is run in comparison.py)
    W, step = 1000, 60
    _, _, fits = dcc_backtest(W, step)

    print(f"Parameters re-estimated {len(fits)} times ({W}-day window, every {step} days):")
    print(f"{'day':>6} {'al_SP':>6} {'be_SP':>6} {'al_TLT':>6} {'be_TLT':>6} "
          f"{'a':>6} {'b':>6} {'rho_bar':>7}")
    for f in fits:
        print(f"{f[0]:>6} " + " ".join(f"{x:>6.3f}" for x in f[1:7]) + f" {f[7]:>7.3f}")
