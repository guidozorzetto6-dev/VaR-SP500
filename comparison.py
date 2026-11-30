import pandas as pd
from pre_processing import returns
from historical_VaR import VaR as historical_VaR
from parametric_VaR import normal_var, W

levels = [0.95, 0.99]    # confidence levels
horizons = [1, 10]       # time horizons (days)
samples = {"Full sample": returns, f"Last {W} days": returns[-W:]}

# Same signature for both methods: (sample, a, T) -> VaR as a positive loss
def historical_from_sample(sample, a, T):
    return float(historical_VaR(a, T, sample))

def normal_from_sample(sample, a, T):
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


if __name__ == "__main__":
    print("S&P 500 VaR (%): historical vs parametric normal\n")
    print(var_table().round(2).to_string())
