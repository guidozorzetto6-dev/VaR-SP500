import numpy as np
from pre_processing import r_p


def _t_day_returns(sample, T):
    """Sorted T-day returns (sums of T consecutive daily returns, overlapping windows), worst first."""
    c = np.concatenate(([0.0], np.cumsum(sample)))
    return np.sort(c[T:] - c[:-T])


# Historical VaR(confidence level, time horizon, sample), vectorised over the confidence level
# sample: return series used to estimate the VaR (default: the portfolio)
def VaR(a, T, sample=r_p):
    a = np.asarray(a)
    RT = _t_day_returns(sample, int(T))
    nT = RT.size
    k = np.clip(np.round(nT * (1 - a)).astype(int), 0, nT - 1)
    return -RT[k]


def cVaR(a, T, sample=r_p):
    a = np.asarray(a)
    RT = _t_day_returns(sample, int(T))
    nT = RT.size
    k = np.clip(np.round(nT * (1 - a)).astype(int), 1, nT)   # number of observations in the tail
    return -np.cumsum(RT)[k - 1] / k                       # mean of the k worst, as a loss


if __name__ == "__main__":
    from plotting import surface, plot_surfaces

    print(f'10-day VaR at 95%: {VaR(0.95, 10) * 100:.2f}%')
    print(f'10-day cVaR at 95%: {cVaR(0.95, 10) * 100:.2f}%')

    plot_surfaces([(surface(VaR, r_p), 'Historical VaR Surface - 50/50 S&P 500 / TLT')], cmap='plasma')
