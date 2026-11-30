import math
import numpy as np
from statistics import NormalDist
from pre_processing import returns

def normal_para_VaR(a, T, m, v):
    """Normal VaR (positive loss). a and T: scalars or arrays, with broadcasting."""
    a = np.asarray(a, dtype=float)
    T = np.asarray(T, dtype=float)
    z = np.vectorize(NormalDist().inv_cdf)(a)
    return z * np.sqrt(T * v) - T * m

def normal_para_cVaR(a, T, m, v):
    a = np.asarray(a, dtype=float)
    T = np.asarray(T, dtype=float)
    z = np.vectorize(NormalDist().inv_cdf)(a)          # positive quantile (e.g. 2.326)  np.vectorize(f) applies f to every element of the array
    phi = np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)       # standard normal density at z
    return np.sqrt(T * v) * phi / (1 - a) - T * m

# Option A: unconditional, over the whole series
m = returns.mean()
v = returns.var(ddof=1)            # sample variance (denominator n-1)

# Option B: rolling window of the last 500 days (consistent with the backtest)
W = 500
m_w = returns[-W:].mean()
v_w = returns[-W:].var(ddof=1)

if __name__ == "__main__":
    print(f"{normal_para_VaR(0.99, 1, m, v) * 100:.2f}%")
    print(f"{normal_para_VaR(0.99, 1, m_w, v_w) * 100:.2f}%")

    print(f"{normal_para_cVaR(0.99, 1, m, v) * 100:.2f}%")
    print(f"{normal_para_cVaR(0.99, 1, m_w, v_w) * 100:.2f}%")

    from plotting import surface, plot_surfaces
    plot_surfaces([
        (surface(normal_para_VaR, m, v),     "Full sample"),
        (surface(normal_para_VaR, m_w, v_w), f"Last {W} observations"),
    ], title="Parametric (normal) VaR Surface - S&P 500")
