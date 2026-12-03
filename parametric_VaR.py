import numpy as np
from statistics import NormalDist
from pre_processing import returns, tlt_returns, w

assert len(returns) == len(tlt_returns)       # same dates, same length


def portfolio_moments(r1, r2, w):
    """Mean and variance of the portfolio w[0]*r1 + w[1]*r2, from the sample covariance matrix."""
    n = len(r1)
    c1 = r1 - r1.mean()
    c2 = r2 - r2.mean()
    var1 = np.sum(c1**2) / (n - 1)
    var2 = np.sum(c2**2) / (n - 1)
    cov = np.sum(c1 * c2) / (n - 1)
    Sigma = np.array([[var1, cov],
                      [cov,  var2]])
    mu = np.array([r1.mean(), r2.mean()])
    return w @ mu, w @ Sigma @ w


def normal_var(a, T, m, v):
    """Normal VaR (positive loss). a and T: scalars or arrays, with broadcasting."""
    a = np.asarray(a, dtype=float)
    T = np.asarray(T, dtype=float)
    z = np.vectorize(NormalDist().inv_cdf)(a)
    return z * np.sqrt(T * v) - T * m


def normal_cvar(a, T, m, v):
    """Normal Expected Shortfall (positive loss)."""
    a = np.asarray(a, dtype=float)
    T = np.asarray(T, dtype=float)
    z = np.vectorize(NormalDist().inv_cdf)(a)          # positive quantile (e.g. 2.326)
    phi = np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)       # standard normal density at z
    return np.sqrt(T * v) * phi / (1 - a) - T * m


# Option A: full sample
m, v = portfolio_moments(returns, tlt_returns, w)

# Option B: last W days only
W = 500
m_w, v_w = portfolio_moments(returns[-W:], tlt_returns[-W:], w)

if __name__ == "__main__":
    print(f"Normal VaR 99% 1d, full sample:   {normal_var(0.99, 1, m, v) * 100:.2f}%")
    print(f"Normal VaR 99% 1d, last {W} days: {normal_var(0.99, 1, m_w, v_w) * 100:.2f}%")
    print(f"Normal ES 99% 1d, full sample:    {normal_cvar(0.99, 1, m, v) * 100:.2f}%")
    print(f"Normal ES 99% 1d, last {W} days:  {normal_cvar(0.99, 1, m_w, v_w) * 100:.2f}%")

    from plotting import surface, plot_surfaces
    plot_surfaces([
        (surface(normal_var, m, v),     "Full sample"),
        (surface(normal_var, m_w, v_w), f"Last {W} observations"),
    ], title="Parametric (normal) VaR Surface - 50/50 S&P 500 / TLT")
