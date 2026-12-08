import time
import pandas as pd

t0 = time.time()
path = 'data/interim/sample_extracts/31Daily Shares Price List -2001-2010/2005 data.xls'
df = pd.read_excel(path, header=None, engine='calamine')
print(f'Loaded {len(df)} rows in {time.time()-t0:.2f}s')

rows = []
cur_company = None
cur_sec_type = 'N'
cur_sub_type = '0000'
cur_name = ''

for idx, r in df.iterrows():
    val0 = str(r[0]) if pd.notnull(r[0]) else ''
    val1 = str(r[1]) if pd.notnull(r[1]) else ''
    if 'Company Id :' in val0:
        parts = val0.split(':')
        cur_company = parts[1].strip() if len(parts) > 1 else ''
        for c in range(1, len(r)):
            cell_s = str(r[c])
            if 'Type :' in cell_s:
                cur_sec_type = cell_s.split(':')[-1].strip()
            elif 'Sub Type :' in cell_s:
                cur_sub_type = cell_s.split(':')[-1].strip()
    elif 'Company Id :' in val1:
        cur_company = str(r[2]).strip() if len(r) > 2 else ''
    elif 'Short Name :' in val0:
        parts = val0.split(':')
        cur_name = parts[1].strip() if len(parts) > 1 else ''
    elif 'Short Name :' in val1:
        cur_name = str(r[2]).strip() if len(r) > 2 else ''
    elif cur_company and ('Day' not in str(r[0])):
        try:
            d = pd.to_datetime(r[0])
            rows.append({
                'date': d.strftime('%Y-%m-%d'),
                'symbol': f'{cur_company}.{cur_sec_type}{cur_sub_type}',
                'company_name': cur_name,
                'high': r[2],
                'low': r[4],
                'close': r[5],
                'trades': r[6],
                'shares': r[7]
            })
        except Exception:
            pass

symbols = set(r['symbol'] for r in rows)
print(f'Parsed {len(rows)} daily price records for {len(symbols)} securities in {time.time()-t0:.2f}s!')
if rows:
    print('Sample record:', rows[0])
    print('Last record:', rows[-1])
