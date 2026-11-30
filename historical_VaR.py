import numpy as np
from pre_processing import ritorni

r_sorted = np.sort(ritorni)
n = len(r_sorted)

# historical VaR(confidence level, horizon time, campione) - vettoriale per broadcasting
# campione: serie di rendimenti su cui stimare il VaR (default: tutta la serie)
def VaR(a, T, campione=ritorni):
    a = np.asarray(a)
    T = int(T)
    c = np.concatenate(([0.0], np.cumsum(campione)))
    RT = np.sort(c[T:] - c[:-T])              
    nT = RT.size
    k = np.clip(np.round(nT * (1 - a)).astype(int), 0, nT - 1)
    return -RT[k]
    
def cVaR(a, T, campione=ritorni):
    a = np.asarray(a)
    T = int(T)
    c = np.concatenate(([0.0], np.cumsum(campione)))
    RT = np.sort(c[T:] - c[:-T])                           # rendimenti a T giorni, dal peggiore
    nT = RT.size
    k = np.clip(np.round(nT * (1 - a)).astype(int), 1, nT)   # numero di osservazioni in coda
    return -np.cumsum(RT)[k - 1] / k                       # media delle k peggiori, in perdita
    

if __name__ == "__main__":
    from plotting import surface, plot_surfaces

    print(f'VaR al 95% a 10 giorni: {VaR(0.95, 10) * 100:.2f}%')
    print(f'cVaR al 95% a 10 giorni: {cVaR(0.95, 10) * 100:.2f}%')

    plot_surfaces([(surface(VaR, ritorni), 'Historical VaR Surface - S&P 500')], cmap='plasma')