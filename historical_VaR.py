import numpy as np
from pre_processing import returns

r_sorted = np.sort(returns)
n = len(r_sorted)

# historical VaR(confidence level, time horizon, sample) - vectorised for broadcasting
# sample: return series used to estimate the VaR (default: the whole series)
def VaR(a, T, sample=returns):
    a = np.asarray(a)
    T = int(T)
    c = np.concatenate(([0.0], np.cumsum(sample)))
    RT = np.sort(c[T:] - c[:-T])
    nT = RT.size
    k = np.clip(np.round(nT * (1 - a)).astype(int), 0, nT - 1)
    return -RT[k]

def cVaR(a, T, sample=returns):
    a = np.asarray(a)
    T = int(T)
    c = np.concatenate(([0.0], np.cumsum(sample)))
    RT = np.sort(c[T:] - c[:-T])                           # T-day returns, worst first
    nT = RT.size
    k = np.clip(np.round(nT * (1 - a)).astype(int), 1, nT)   # number of observations in the tail
    return -np.cumsum(RT)[k - 1] / k                       # mean of the k worst, as a loss


if __name__ == "__main__":
    from plotting import surface, plot_surfaces

    print(f'10-day VaR at 95%: {VaR(0.95, 10) * 100:.2f}%')
    print(f'10-day cVaR at 95%: {cVaR(0.95, 10) * 100:.2f}%')

    plot_surfaces([(surface(VaR, returns), 'Historical VaR Surface - S&P 500')], cmap='plasma')
