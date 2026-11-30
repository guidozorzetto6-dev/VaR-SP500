import math
import numpy as np
from statistics import NormalDist
from pre_processing import ritorni

def normal_para_VaR(a, T, m, v):
    """VaR normale (perdita positiva). a e T: scalari o array, con broadcasting."""
    a = np.asarray(a, dtype=float)
    T = np.asarray(T, dtype=float)
    z = np.vectorize(NormalDist().inv_cdf)(a)
    return z * np.sqrt(T * v) - T * m  

def normal_para_cVaR(a, T, m, v):
    a = np.asarray(a, dtype=float)
    T = np.asarray(T, dtype=float)
    z = np.vectorize(NormalDist().inv_cdf)(a)          # quantile positivo (es. 2.326)  np.vectorize(f) applica f ad ogni elemento dell'array
    phi = np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)       # densità normale standard in z,
    return np.sqrt(T * v) * phi / (1 - a) - T * m

# Opzione A: incondizionata, su tutta la serie  
m = ritorni.mean()
v = ritorni.var(ddof=1)            # varianza campionaria (denominatore n-1)

# Opzione B: finestra mobile degli ultimi 500 giorni (coerente con il backtest)
W = 500
m_w = ritorni[-W:].mean()
v_w = ritorni[-W:].var(ddof=1)

if __name__ == "__main__":
    print(f"{normal_para_VaR(0.99, 1, m, v) * 100:.2f}%")
    print(f"{normal_para_VaR(0.99, 1, m_w, v_w) * 100:.2f}%")

    print(f"{normal_para_cVaR(0.99, 1, m, v) * 100:.2f}%")
    print(f"{normal_para_cVaR(0.99, 1, m_w, v_w) * 100:.2f}%")

    from plotting import surface, plot_surfaces
    plot_surfaces([
        (surface(normal_para_VaR, m, v),     "Campione intero"),
        (surface(normal_para_VaR, m_w, v_w), f"Ultime {W} osservazioni"),
    ], titolo="Parametric (normal) VaR Surface - S&P 500")