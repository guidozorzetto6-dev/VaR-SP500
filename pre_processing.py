# Load the S&P 500 and TLT price series, align them on common dates and build the portfolio returns
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent     # the CSV files are next to this script

# S&P 500 from FRED: holidays appear as rows with an empty Close
sp500 = pd.read_csv(DATA_DIR / 'SP500.csv', parse_dates=['observation_date'], index_col='observation_date')['Close']
# TLT adjusted close from Yahoo Finance
tlt = pd.read_csv(DATA_DIR / 'TLT.csv', parse_dates=['Date'], index_col='Date')['Adj Close']

# Keep only the dates where both series have a price (drops empty rows and mismatched days)
prices = pd.concat({'SP500': sp500, 'TLT': tlt}, axis=1, join='inner').dropna()
dates = prices.index

# Simple returns: (today - yesterday) / yesterday
all_returns = prices.pct_change().dropna()

returns = all_returns['SP500'].to_numpy()      # S&P 500 returns
tlt_returns = all_returns['TLT'].to_numpy()    # TLT returns, aligned on the same dates

# Portfolio rebalanced daily to constant weights (S&P 500, TLT)
w = np.array([0.5, 0.5])
r_p = w[0] * returns + w[1] * tlt_returns
