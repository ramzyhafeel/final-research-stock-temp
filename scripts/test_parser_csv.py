import time
import pandas as pd

t0 = time.time()
path = 'data/interim/sample_extracts/40Daily Shares Price List -2021-2025/2023 Data.csv'
df = pd.read_csv(path, skiprows=2, low_memory=False)
print(f'Loaded {len(df)} rows in {time.time()-t0:.2f}s')
print('Columns:', list(df.columns))
print(df.head(2))

# Check unique companies
companies = df[df.columns[0]].dropna().unique()
print(f'Unique companies in 2023 Data.csv: {len(companies)}')
