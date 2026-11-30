import numpy as np
import matplotlib.pyplot as plt

# Griglia comune per tutte le superfici VaR
livelli_confidenza = np.linspace(0.90, 0.999, 50)
orizzonti_T = np.arange(1, 31)

# Griglia 2D: X = confidenza (%), Y = orizzonte T  ->  shape (30, 50)
X, Y = np.meshgrid(livelli_confidenza * 100, orizzonti_T)


def surface(f, *args):
    """Z[i, j] = f(livelli[j], T[i], *args) in %, shape (30, 50).
    f prende un array di confidenze e un T intero (vale sia per lo storico sia per il parametrico)."""
    return np.array([f(livelli_confidenza, T, *args) for T in orizzonti_T]) * 100


def plot_surfaces(superfici, titolo=None, cmap="viridis", ncols=None, stessa_scala=True):
    """superfici: lista di (Z, sottotitolo). Un grafico 3D per ciascuna, su una griglia di subplot.
    stessa_scala=True usa lo stesso asse z e gli stessi colori, per confrontare le superfici."""
    n = len(superfici)
    ncols = ncols or n
    nrows = -(-n // ncols)                                  # divisione arrotondata per eccesso
    zmax = max(Z.max() for Z, _ in superfici)

    fig = plt.figure(figsize=(7 * ncols, 6 * nrows))
    for k, (Z, sottotitolo) in enumerate(superfici, 1):
        assert Z.shape == X.shape
        ax = fig.add_subplot(nrows, ncols, k, projection="3d")
        scala = dict(vmin=0, vmax=zmax) if stessa_scala else {}
        sup = ax.plot_surface(X, Y, Z, cmap=cmap, edgecolor="none", alpha=0.9, **scala)
        ax.set_title(sottotitolo)
        ax.set_xlabel("Confidenza (%)", labelpad=10)
        ax.set_ylabel("Orizzonte T (giorni)", labelpad=10)
        ax.set_zlabel("VaR (%)", labelpad=10)
        if stessa_scala:
            ax.set_zlim(0, zmax)
        else:
            fig.colorbar(sup, ax=ax, shrink=0.5, aspect=10, pad=0.12, label="Perdita potenziale (%)")
        ax.view_init(elev=25, azim=-135)                    # inquadratura che mostra meglio la curva

    if titolo:
        fig.suptitle(titolo, fontsize=14)
    plt.tight_layout()
    if stessa_scala:
        # scala unica -> una sola barra dei colori per tutta la figura
        fig.subplots_adjust(right=0.88)
        fig.colorbar(sup, cax=fig.add_axes([0.91, 0.25, 0.015, 0.5]), label="Perdita potenziale (%)")
    plt.show()


if __name__ == "__main__":
    # Confronto: storico vs parametrico normale, campione intero vs ultime W osservazioni
    from pre_processing import ritorni
    from historical_VaR import VaR
    from parametric_VaR import normal_para_VaR, m, v, m_w, v_w, W

    plot_surfaces([
        (surface(VaR, ritorni),             "Storico - campione intero"),
        (surface(VaR, ritorni[-W:]),        f"Storico - ultime {W} osservazioni"),
        (surface(normal_para_VaR, m, v),     "Normale - campione intero"),
        (surface(normal_para_VaR, m_w, v_w), f"Normale - ultime {W} osservazioni"),
    ], titolo="VaR Surface - S&P 500", ncols=2)
