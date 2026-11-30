#import the S&P time series
import csv
from datetime import datetime
import numpy as np

prices = []
# Open the file and read each row as a dictionary {Date: 2022/22/3, Close: 22345}
with open('SP500.csv', mode='r', encoding='utf-8') as file:
    reader = csv.DictReader(file, delimiter=',')
    for r in reader: # Skip any empty rows or rows with missing values
        if not r['Close'].strip():
            continue
        prices.append(float(r['Close']))

#compute the returns
p = np.array(prices)

# np.diff(p) automatically computes (today - yesterday) for every day
returns = np.diff(p) / p[:-1]
