import numpy as np
import matplotlib.pyplot as plt

# Common grid for all VaR surfaces
confidence_levels = np.linspace(0.90, 0.999, 50)
horizons_T = np.arange(1, 31)

# 2D grid: X = confidence (%), Y = horizon T  ->  shape (30, 50)
X, Y = np.meshgrid(confidence_levels * 100, horizons_T)


def surface(f, *args):
    """Z[i, j] = f(levels[j], T[i], *args) in %, shape (30, 50).
    f takes an array of confidence levels and an integer T (works for both the historical and the parametric VaR)."""
    return np.array([f(confidence_levels, T, *args) for T in horizons_T]) * 100


def plot_surfaces(surfaces, title=None, cmap="viridis", ncols=None, same_scale=True):
    """surfaces: list of (Z, subtitle). One 3D plot for each, on a grid of subplots.
    same_scale=True uses the same z axis and the same colours, to compare the surfaces."""
    n = len(surfaces)
    ncols = ncols or n
    nrows = -(-n // ncols)                                  # ceiling division
    zmax = max(Z.max() for Z, _ in surfaces)

    fig = plt.figure(figsize=(7 * ncols, 6 * nrows))
    for k, (Z, subtitle) in enumerate(surfaces, 1):
        assert Z.shape == X.shape
        ax = fig.add_subplot(nrows, ncols, k, projection="3d")
        scale = dict(vmin=0, vmax=zmax) if same_scale else {}
        surf = ax.plot_surface(X, Y, Z, cmap=cmap, edgecolor="none", alpha=0.9, **scale)
        ax.set_title(subtitle)
        ax.set_xlabel("Confidence (%)", labelpad=10)
        ax.set_ylabel("Horizon T (days)", labelpad=10)
        ax.set_zlabel("VaR (%)", labelpad=10)
        if same_scale:
            ax.set_zlim(0, zmax)
        else:
            fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.12, label="Potential loss (%)")
        ax.view_init(elev=25, azim=-135)                    # viewing angle that best shows the curve

    if title:
        fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    if same_scale:
        # single scale -> one colour bar for the whole figure
        fig.subplots_adjust(right=0.88)
        fig.colorbar(surf, cax=fig.add_axes([0.91, 0.25, 0.015, 0.5]), label="Potential loss (%)")
    plt.show()


if __name__ == "__main__":
    # Comparison: historical vs parametric normal, full sample vs last W observations
    from pre_processing import r_p
    from historical_VaR import VaR
    from parametric_VaR import normal_var, m, v, m_w, v_w, W

    plot_surfaces([
        (surface(VaR, r_p),                  "Historical - full sample"),
        (surface(VaR, r_p[-W:]),             f"Historical - last {W} observations"),
        (surface(normal_var, m, v),          "Normal - full sample"),
        (surface(normal_var, m_w, v_w),      f"Normal - last {W} observations"),
    ], title="VaR Surface - 50/50 S&P 500 / TLT portfolio", ncols=2)
