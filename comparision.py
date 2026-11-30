import pandas as pd
from pre_processing import ritorni
from historical_VaR import VaR as historical_VaR
from parametric_VaR import normal_para_VaR, W

livelli = [0.95, 0.99]   # livelli di confidenza
orizzonti = [1, 10]      # orizzonti temporali (giorni)
campioni = {"Campione intero": ritorni, f"Ultimi {W} giorni": ritorni[-W:]}

# Stessa firma per entrambi i metodi: (campione, a, T) -> VaR come perdita positiva
def var_storico(campione, a, T):
    return float(historical_VaR(a, T, campione))

def var_normale(campione, a, T):
    return float(normal_para_VaR(a, T, campione.mean(), campione.var(ddof=1)))

metodi = {"Storico": var_storico, "Normale": var_normale}


def tabella_var():
    """VaR in % per campione x metodo (righe) e confidenza x orizzonte (colonne)."""
    righe, valori = [], []
    for nome_c, camp in campioni.items():
        per_metodo = {}
        for nome_m, f in metodi.items():
            per_metodo[nome_m] = [f(camp, a, T) * 100 for a in livelli for T in orizzonti]
            righe.append((nome_c, nome_m))
            valori.append(per_metodo[nome_m])
        # differenza > 0: lo storico e' piu' prudente della normale
        righe.append((nome_c, "Storico - Normale"))
        valori.append([s - n for s, n in zip(per_metodo["Storico"], per_metodo["Normale"])])

    colonne = pd.MultiIndex.from_product(
        [[f"{a:.0%}" for a in livelli], [f"{T}g" for T in orizzonti]],
        names=["Confidenza", "Orizzonte"])
    indice = pd.MultiIndex.from_tuples(righe, names=["Campione", "Metodo"])
    return pd.DataFrame(valori, index=indice, columns=colonne)


if __name__ == "__main__":
    print("VaR S&P 500 (%): storico vs parametrico normale\n")
    print(tabella_var().round(2).to_string())
