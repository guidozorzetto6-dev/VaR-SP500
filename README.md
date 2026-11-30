# VaR-SP500

Estimation of **Value at Risk (VaR)** and **Expected Shortfall (ES)** for the S&P 500 index, using the **historical** and **parametric normal** methods, and **backtesting** of the model with the **Christoffersen** and **Berkowitz** tests.

Data: daily closing prices of the S&P 500 from 21/11/2016 to 19/11/2026 (2512 returns), from FRED (series `SP500`).

## Structure

| File | Contents |
|---|---|
| `pre_processing.py` | Reads `SP500.csv` and computes daily simple returns |
| `historical_VaR.py` | Historical T-day VaR and ES (cumulative returns over overlapping windows) |
| `parametric_VaR.py` | VaR and ES assuming normally distributed returns, with √T scaling |
| `comparision.py` | Comparison table, historical vs normal (95%/99%, 1 and 10 days) |
| `plotting.py` | 3D VaR surfaces as confidence (90–99.9%) and horizon (1–30 days) vary |
| `backtesting.py` | Backtest on a 500-day rolling window: Christoffersen and Berkowitz tests |

## Installation and usage

```bash
pip install -r requirements.txt
```

The scripts must be run **from the project folder**, because `SP500.csv` is read with a relative path:

```bash
python comparision.py     # historical vs normal VaR table
python plotting.py        # 3D VaR surfaces
python backtesting.py     # Christoffersen and Berkowitz tests
```

## Methodology

**Historical VaR**: empirical quantile of T-day returns, obtained as sums of T consecutive daily returns. The ES is the mean of the losses beyond the VaR.

**Normal VaR**: `VaR = z_a · σ · √T − μ · T`, with mean and variance estimated on the sample. ES: `σ · √T · φ(z_a) / (1 − a) − μ · T`.

**Backtesting** (normal VaR at 99%, 1 day): for each day t from the 501st onwards, the mean and variance are estimated on the previous 500 days, the VaR is computed, and an exception is recorded if the realised return is lower than −VaR.

- **Christoffersen**: unconditional coverage (LR_uc, χ² with 1 d.f.), independence of exceptions via a first-order Markov chain (LR_ind, χ² with 1 d.f.) and conditional coverage (LR_cc = LR_uc + LR_ind, χ² with 2 d.f.).
- **Berkowitz**: the standardised returns z_t should be i.i.d. N(0,1). An AR(1) is fitted to z_t and compared with H0 (c = 0, ρ = 0, σ² = 1) through a likelihood ratio (χ² with 3 d.f.).

## Results

**VaR (% loss)**

| Sample | Method | 95% 1d | 95% 10d | 99% 1d | 99% 10d |
|---|---|---:|---:|---:|---:|
| Full sample | Historical | 1.69 | 4.70 | 3.35 | 9.50 |
| Full sample | Normal | 1.83 | 5.42 | 2.61 | 7.89 |
| Last 500 days | Historical | 1.57 | 3.48 | 2.71 | 6.37 |
| Last 500 days | Normal | 1.67 | 4.99 | 2.38 | 7.24 |

At 99% the historical VaR exceeds the normal one on the full sample: the actual tails are heavier than those of the normal distribution.

**Backtest (normal VaR 99%, 500-day window, 2012 days tested)**

| Test | Statistic | p-value |
|---|---:|---:|
| Observed / expected exceptions | 51 / 20.1 | |
| Christoffersen: unconditional coverage | 33.59 | 6.8e-09 |
| Christoffersen: independence | 13.61 | 2.3e-04 |
| Christoffersen: conditional coverage | 47.20 | 5.6e-11 |
| Berkowitz (AR(1): ρ = −0.13, σ² = 1.20) | 77.19 | 1.2e-16 |

The normal model is **rejected** by all tests. There are more than twice as many exceptions as expected, and they tend to cluster in time, which points to volatility clustering. The standardised returns also show a variance greater than 1. A model with conditional volatility (for example EWMA or GARCH) or with heavier tails (Student's t) would be more suitable.

## References

- Dowd, K. (2005). *Measuring Market Risk*, 2nd ed. Wiley.
- Christoffersen, P. (1998). Evaluating Interval Forecasts. *International Economic Review*, 39(4), 841–862.
- Berkowitz, J. (2001). Testing Density Forecasts, With Applications to Risk Management. *Journal of Business & Economic Statistics*, 19(4), 465–474.
