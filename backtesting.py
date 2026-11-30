import numpy as np
import math
from pre_processing import ritorni
from parametric_VaR import normal_para_VaR

def xlogy(k, y): #return 0 when the log can't be calculated
        return 0.0 if k == 0 else k * math.log(y)

def Christoffersen_test(I,a): #a confidence level and I sequence of exception (0,0,1,0,1,1...)
    I = np.asarray(I, dtype=int)
    n = len(I)          # numero di osservazioni
    x = int(np.sum(I))  # numero di eccezioni osservate
    p = 1 - a           #prob of exception under H0
    pi_hat = x/n        #estimator of the prob of exceeding

   
    ll_0 = xlogy(n - x, 1 - p) + xlogy(x, p)              
    ll_b = xlogy(n - x, 1 - pi_hat) + xlogy(x, pi_hat)  
    LR_uc = -2 * (ll_0 - ll_b)
    pval_uc  = math.erfc(math.sqrt(max(LR_uc, 0.0) / 2))

    # 1. costruisco le coppie (ieri, oggi)
    codice = 2 * I[:-1] + I[1:]                              # ieri = I[:-1], oggi = I[1:]
    # 2. calcolo n00 n01 n10 n11 (e controllo che sommino al numero di coppie)
    n00, n01, n10, n11 = np.bincount(codice, minlength=4)    # codici 0,1,2,3 = 00,01,10,11
   
    if (n10 + n11 == 0) or (n00 + n01 == 0):
        # pi_11 o pi_01 non definiti: nessuna eccezione (o solo eccezioni) nel campione
        print("Indipendenza non calcolabile: nessuna transizione da uno dei due stati.")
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
        pval_cc = math.exp(-max(LR_cc, 0.0) / 2)  
                     # chi2 con 2 gdl

    return {"n": n, "violazioni": x, "attese": p * n,
            "LR_uc": LR_uc, "pval_uc": pval_uc,
            "LR_ind": LR_ind, "pval_ind": pval_ind,
            "LR_cc": LR_cc, "pval_cc": pval_cc}

# Berkowitz approach
def stima_ar1(z):
    
    z = np.asarray(z, dtype=float)
    z_ieri = z[:-1]                                    # punto 1: coppie (ieri, oggi), lunghe T-1
    z_oggi = z[1:]
    rho = np.cov(z_ieri, z_oggi, ddof=1)[0, 1] / np.var(z_ieri, ddof=1)   # punto 2: stime
    c = z_oggi.mean() - rho * z_ieri.mean()
    residui = z_oggi - c - rho * z_ieri
    sigma2 = np.mean(residui ** 2)
    return c, rho, sigma2

def berkowitz_condizionale(z):
    z = np.asarray(z, dtype=float)
    z_oggi = z[1:]
    n = len(z_oggi)                                   # T - 1 coppie
    c, rho, sigma2 = stima_ar1(z)

    L0 = -n / 2 * math.log(2 * math.pi) - 0.5 * np.sum(z_oggi ** 2)             # H0: z i.i.d. N(0,1)
    L1 = -n / 2 * (math.log(2 * math.pi) + math.log(sigma2) + 1)               # H1: AR(1) stimato
    LR = max(-2 * (L0 - L1), 0.0)

    pval = math.erfc(math.sqrt(LR / 2)) + math.sqrt(2 * LR / math.pi) * math.exp(-LR / 2)
    return {"c": c, "rho": rho, "sigma2": sigma2, "L0": L0, "L1": L1, "LR": LR, "pval": pval}

#calcolo della serie di eccedenze 0/1 e dei rendimenti standardizzati
#Per ogni giorno t, a partire dal 501°:
#prendi i 500 rendimenti precedenti (giorni t − 500 … t − 1);
#calcoli media e varianza su quei giorni;
#calcoli il VaR (una perdita positiva);
#confronti con il rendimento realizzato del giorno t: se ritorni[t] < -VaR, metti 1 in I, altrimenti 0.
if __name__ == "__main__":
    N=len(ritorni)
    W = 500
    a  = 0.99
    I = np.zeros(N - W)
    z = np.zeros(N - W)                                   # prima del ciclo, accanto a I
    for t in range(W, N):
        finestra = ritorni[t-W : t]
        m = finestra.mean()
        v = finestra.var(ddof=1)
        VaR_t = normal_para_VaR(a, 1, m, v)
        if ritorni[t] < -VaR_t:
            I[t - W] = 1
        z[t - W] = (ritorni[t] - m) / np.sqrt(v)          # rendimento standardizzato

    print(len(I), I.sum(), I.mean())

    # Christoffersen: copertura incondizionata, indipendenza, copertura condizionata
    print(Christoffersen_test(I, a))

    # Berkowitz: test sull'intera serie z
    print(berkowitz_condizionale(z))