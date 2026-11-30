#import the S&P time series
import csv
from datetime import datetime
import numpy as np

prezzi = []
# Apre il file e lo legge per creare un dizionario {dat:2022/22/3, Close: 22345}
with open('SP500.csv', mode='r', encoding='utf-8') as file:
    lettore = csv.DictReader(file, delimiter=',')
    for r in lettore: # Salta eventuali righe vuote o con valori mancanti
        if not r['Close'].strip(): 
            continue
        prezzi.append(float(r['Close']))

#calcolare i ritorni
p = np.array(prezzi)

# np.diff(p) calcola automaticamente (oggi - ieri) per tutti i giorni
ritorni = np.diff(p) / p[:-1]

p_cVaR = sor


   






 