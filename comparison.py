import numpy as np
import pandas as pd
from statistics import NormalDist
from numpy.lib.stride_tricks import sliding_window_view
from pre_processing import r_p
from historical_VaR import VaR as historical_VaR
from parametric_VaR import normal_var, W
from variance_model import ewma, dcc_backtest
from backtesting import christoffersen_test, berkowitz_conditional

levels = [0.95, 0.99]    # confidence levels
horizons = [1, 10]       # time horizons (days)
samples = {"Full sample": r_p, f"Last {W} days": r_p[-W:]}

# Same signature for both methods: (sample, a, T) -> VaR as a positive loss
def historical_from_sample(sample, a, T):
    return float(historical_VaR(a, T, sample))

def normal_from_sample(sample, a, T):
    # the sample variance of the portfolio returns equals w' Sigma w
    return float(normal_var(a, T, sample.mean(), sample.var(ddof=1)))

methods = {"Historical": historical_from_sample, "Normal": normal_from_sample}


def var_table():
    """VaR in % by sample x method (rows) and confidence x horizon (columns)."""
    rows, values = [], []
    for sample_name, smp in samples.items():
        by_method = {}
        for method_name, f in methods.items():
            by_method[method_name] = [f(smp, a, T) * 100 for a in levels for T in horizons]
            rows.append((sample_name, method_name))
            values.append(by_method[method_name])
        # difference > 0: the historical VaR is more conservative than the normal one
        rows.append((sample_name, "Historical - Normal"))
        values.append([h - n for h, n in zip(by_method["Historical"], by_method["Normal"])])

    columns = pd.MultiIndex.from_product(
        [[f"{a:.0%}" for a in levels], [f"{T}d" for T in horizons]],
        names=["Confidence", "Horizon"])
    index = pd.MultiIndex.from_tuples(rows, names=["Sample", "Method"])
    return pd.DataFrame(values, index=index, columns=columns)


# ---------------------------------------------------------------------------
# Out-of-sample backtest of every model on the 50% S&P 500 / 50% TLT portfolio.
# Same test period (days W_BT..N-1), 1-day horizon, at 95% and 99% confidence:
# each forecast for day t only uses data up to day t-1.
# ---------------------------------------------------------------------------
W_BT = 1000                  # estimation window of the backtest (days)
STEP = 60                    # re-estimation frequency of the DCC-GARCH (days)
CONF_LEVELS = [0.95, 0.99]   # confidence levels of the backtested VaR
N = len(r_p)
r_test = r_p[W_BT:N]                                     # realised returns in the test period
windows = sliding_window_view(r_p, W_BT)[:N - W_BT]      # windows[i] = r_p[i : i+W_BT], before day W_BT+i
m_roll = windows.mean(axis=1)                            # window mean, for the parametric models
inv_cdf = np.vectorize(NormalDist().inv_cdf)

HISTORICAL = f"Historical ({W_BT}-day window)"


def parametric_forecasts():
    """Forecast mean and variance of every normal-based model for each test day.
    They do not depend on the confidence level, so they are computed only once."""
    sigma2_ewma, _ = ewma(r_p, lam=0.94)                  # sigma2[t]: forecast for day t
    m_fixed, s2_fixed, _ = dcc_backtest(W_BT, N - W_BT)   # parameters estimated only once
    m_refit, s2_refit, _ = dcc_backtest(W_BT, STEP)
    return {
        f"Normal ({W_BT}-day window)":      (m_roll, windows.var(axis=1, ddof=1)),
        "EWMA (lambda = 0.94)":             (m_roll, sigma2_ewma[W_BT:N]),
        "DCC-GARCH (fixed parameters)":     (m_fixed, s2_fixed),
        f"DCC-GARCH (re-fit every {STEP} d)": (m_refit, s2_refit),
    }


def historical_pit():
    """Standardised returns of the historical model: z = inv_cdf of the empirical PIT."""
    u = ((windows < r_test[:, None]).sum(axis=1) + 1) / (W_BT + 2)   # rank in (0, 1)
    return inv_cdf(u)


def test_row(var, z, conf, alpha):
    """Exceptions and p-values of the Christoffersen and Berkowitz tests for one model."""
    I = (r_test < -var).astype(int)
    cf = christoffersen_test(I, conf)
    bk = berkowitz_conditional(z)
    p = [cf["pval_uc"], cf["pval_ind"], cf["pval_cc"], bk["pval"]]
    return {
        "Mean VaR %":    var.mean() * 100,
        "Exceptions":    cf["violations"],
        "Expected":      cf["expected"],
        "Freq. %":       cf["violations"] / cf["n"] * 100,
        "p UC":          p[0],
        "p IND":         p[1],
        "p CC":          p[2],
        "p Berkowitz":   p[3],
        "Tests passed":  f"{sum(pi >= alpha for pi in p)}/4",
    }


def comparison_table(levels=CONF_LEVELS, alpha=0.05):
    """Backtest of every model at every confidence level; rows = (model, confidence)."""
    forecasts = parametric_forecasts()
    z_hist = historical_pit()
    rows = {}
    for conf in levels:
        var = np.array([historical_VaR(conf, 1, win) for win in windows])
        rows[(HISTORICAL, f"{conf:.0%}")] = test_row(var, z_hist, conf, alpha)
        for name, (m, s2) in forecasts.items():
            z = (r_test - m) / np.sqrt(s2)
            rows[(name, f"{conf:.0%}")] = test_row(normal_var(conf, 1, m, s2), z, conf, alpha)

    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["Model", "Confidence"])
    order = [HISTORICAL, *forecasts]                     # keep the two levels of a model together
    return table.reindex(order, level="Model")


if __name__ == "__main__":
    print("VaR (%) of the 50/50 S&P 500 / TLT portfolio: historical vs parametric normal\n")
    print(var_table().round(2).to_string())

    table = comparison_table()
    levels = " and ".join(f"{c:.0%}" for c in CONF_LEVELS)
    print(f"\n\nOut-of-sample backtest: VaR {levels}, 1 day, 50/50 S&P 500 / TLT portfolio")
    print(f"Test days: {W_BT}..{N - 1} ({N - W_BT} observations); a test is passed if p >= 5%")
    print("Berkowitz tests the whole forecast distribution, so its p-value does not depend on the confidence level\n")
    fmt = {"Mean VaR %": "{:.2f}".format, "Expected": "{:.1f}".format, "Freq. %": "{:.2f}".format,
           **{c: "{:.1e}".format for c in ["p UC", "p IND", "p CC", "p Berkowitz"]}}
    print(table.to_string(formatters=fmt))
