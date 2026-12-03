# VaR – S&P 500 / TLT portfolio

Estimation and backtesting of **Value at Risk (VaR)** and **Expected Shortfall (ES)** for a portfolio of 50% S&P 500 and 50% TLT (US long-term Treasury bonds), rebalanced daily.

Five models are compared: **historical simulation**, **normal** with a rolling window, **EWMA** (RiskMetrics), and a **DCC-GARCH(1,1)** with fixed or periodically re-estimated parameters. All of them are evaluated out of sample, at 95% and 99% confidence, with the **Christoffersen** and **Berkowitz** tests.

GARCH, DCC and the tests are implemented from scratch with NumPy (maximum likelihood estimation through a vectorised grid search), without econometrics libraries.

Data: daily prices from 22/11/2016 to 19/11/2026 (2512 returns on common trading days).
- S&P 500: closing level from FRED (series `SP500`)
- TLT: adjusted close from Yahoo Finance

## Structure

| File | Contents |
|---|---|
| `pre_processing.py` | Reads `SP500.csv` and `TLT.csv`, aligns the dates, computes simple returns and the portfolio returns |
| `historical_VaR.py` | Historical T-day VaR and ES (cumulative returns over overlapping windows) |
| `parametric_VaR.py` | VaR and ES assuming normally distributed returns, with √T scaling; portfolio mean and variance from the covariance matrix |
| `variance_model.py` | EWMA variance; DCC-GARCH(1,1): univariate GARCH, dynamic correlation, portfolio variance, rolling out-of-sample forecast |
| `backtesting.py` | Formulas of the Christoffersen and Berkowitz tests (functions only, nothing is run) |
| `comparison.py` | VaR table (historical vs normal); runs the out-of-sample backtest of every model and compares them |
| `plotting.py` | 3D VaR surfaces as confidence (90–99.9%) and horizon (1–30 days) vary |

## Installation and usage

```bash
pip install -r requirements.txt
```

The CSV files are located relative to the scripts, so they can be run from any folder:

```bash
python comparison.py      # VaR table and backtest of all models (~15 s)
python variance_model.py  # EWMA and DCC-GARCH: estimated parameters, forecast for tomorrow, re-estimation history
python plotting.py        # 3D VaR surfaces
```

## Methodology

**Portfolio returns**: `r_p = 0.5 · r_SP500 + 0.5 · r_TLT` (constant weights, daily rebalancing).

**Historical VaR**: empirical quantile of T-day returns, obtained as sums of T consecutive daily returns. The ES is the mean of the losses beyond the VaR.

**Normal VaR**: `VaR = z_a · σ · √T − μ · T`, with `σ² = w' Σ w`. ES: `σ · √T · φ(z_a) / (1 − a) − μ · T`.

**EWMA**: `σ²_t = λ σ²_{t−1} + (1 − λ) r²_{t−1}`, with λ = 0.94.

**DCC-GARCH(1,1)** (Engle, 2002):
1. A GARCH(1,1) for each asset, `σ²_t = ω + α r²_{t−1} + β σ²_{t−1}`, estimated by maximum likelihood with variance targeting.
2. Standardised residuals `ε_t = r_t / σ_t`.
3. Dynamic correlation `Q_t = (1 − a − b) Q̄ + a ε_{t−1} ε'_{t−1} + b Q_{t−1}`, normalised to `ρ_t`; (a, b) estimated by maximum likelihood.
4. Portfolio variance `σ²_p = w₁² σ²₁ + w₂² σ²₂ + 2 w₁ w₂ ρ σ₁ σ₂`, then the normal VaR.

**Backtesting** (VaR 95% and 99%, 1 day), run by `comparison.py` with the tests in `backtesting.py`: all models are tested on the same days, and every forecast for day t uses only data up to t − 1. The forecast mean and variance do not depend on the confidence level, so they are computed once and used for both levels. An exception is recorded when the realised return is lower than −VaR.

- **Christoffersen**: unconditional coverage (LR_uc, χ² with 1 d.f.), independence of exceptions via a first-order Markov chain (LR_ind, χ² with 1 d.f.) and conditional coverage (LR_cc = LR_uc + LR_ind, χ² with 2 d.f.).
- **Berkowitz**: the standardised returns z_t should be i.i.d. N(0,1). An AR(1) is fitted to z_t and compared with H0 (c = 0, ρ = 0, σ² = 1) through a likelihood ratio (χ² with 3 d.f.). For the historical model, z_t is obtained from the empirical PIT: `z_t = Φ⁻¹(rank of r_t in the window)`. The test uses the whole forecast distribution, so its result is the same at 95% and 99%.

## Results

**VaR of the portfolio (% loss)**

| Sample | Method | 95% 1d | 95% 10d | 99% 1d | 99% 10d |
|---|---|---:|---:|---:|---:|
| Full sample | Historical | 1.07 | 3.44 | 1.77 | 5.98 |
| Full sample | Normal | 1.10 | 3.30 | 1.57 | 4.77 |
| Last 500 days | Historical | 0.96 | 3.02 | 2.05 | 4.41 |
| Last 500 days | Normal | 1.09 | 3.30 | 1.55 | 4.76 |

At 99% the historical VaR exceeds the normal one: the actual tails are heavier than those of the normal distribution.

**Out-of-sample backtest** (1-day VaR, 1000-day estimation window, 1512 test days from 12/11/2020; a test is passed if p ≥ 5%; expected exceptions: 75.6 at 95%, 15.1 at 99%)

| Model | Conf. | Mean VaR % | Exceptions | p UC | p IND | p CC | p Berkowitz | Tests passed |
|---|:---:|---:|---:|---:|---:|---:|---:|:---:|
| Historical | 95% | 1.17 | 87 | 0.19 | 4.1e-03 | 6.8e-03 | 0.50 | 2/4 |
| | 99% | 1.85 | 16 | 0.82 | 0.16 | 0.36 | 0.50 | **4/4** |
| Normal | 95% | 1.20 | 81 | 0.53 | 0.01 | 0.04 | 0.49 | 2/4 |
| | 99% | 1.71 | 27 | 5.7e-03 | 0.09 | 5.3e-03 | 0.49 | 2/4 |
| EWMA (λ = 0.94) | 95% | 1.12 | 89 | 0.12 | 0.91 | 0.30 | 0.09 | **4/4** |
| | 99% | 1.59 | 33 | 6.4e-05 | 0.75 | 3.2e-04 | 0.09 | 2/4 |
| DCC-GARCH, fixed parameters | 95% | 0.97 | 132 | 1.5e-09 | 0.12 | 3.4e-09 | 1.6e-19 | 1/4 |
| | 99% | 1.39 | 48 | 1.3e-11 | 0.08 | 2.3e-11 | 1.6e-19 | 1/4 |
| DCC-GARCH, re-fit every 60 days | 95% | 1.11 | 85 | 0.28 | 0.70 | 0.51 | 0.22 | **4/4** |
| | 99% | 1.59 | 33 | 6.4e-05 | 0.75 | 3.2e-04 | 0.22 | 2/4 |

Main findings:

- **The best model depends on the confidence level.** At 95% EWMA and the re-estimated DCC-GARCH pass all four tests. At 99% only historical simulation does. No model passes everything at both levels.
- **The normal distribution works in the body, not in the tail.** At 95% the normal-based models have the right number of exceptions, at 99% they have about twice as many as expected (27–48 against 15.1): the real tails are heavier than the normal ones.
- **Conditional volatility fixes the clustering.** EWMA and the re-estimated DCC-GARCH have independent exceptions at both levels (p IND ≥ 0.70). Historical simulation and the normal model with a fixed window react slowly to changes in volatility, so their exceptions cluster. This is clear at 95% (p IND = 0.004 and 0.01). At 99% there are too few exceptions for the independence test to detect it.
- **The stock–bond correlation changed sign.** The long-run correlation estimated by the DCC moves from −0.34 (window ending in 2020) to +0.15 (window ending in 2026), after the 2022 inflation shock. The DCC with fixed parameters still assumes the hedge of the early sample, so it underestimates the risk at both levels (132 and 48 exceptions). Re-estimating every 60 days brings the exceptions to 85 and 33.
- **Next step:** a model that combines conditional volatility with heavier tails, for example filtered historical simulation (historical quantiles of the GARCH-standardised returns) or GARCH with Student's t innovations.

## References

- Dowd, K. (2005). *Measuring Market Risk*, 2nd ed. Wiley.
- Christoffersen, P. (1998). Evaluating Interval Forecasts. *International Economic Review*, 39(4), 841–862.
- Berkowitz, J. (2001). Testing Density Forecasts, With Applications to Risk Management. *Journal of Business & Economic Statistics*, 19(4), 465–474.
- Engle, R. (2002). Dynamic Conditional Correlation: A Simple Class of Multivariate GARCH Models. *Journal of Business & Economic Statistics*, 20(3), 339–350.
- J.P. Morgan/Reuters (1996). *RiskMetrics – Technical Document*, 4th ed.
