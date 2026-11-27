"""Data generation and validation. Each store/product is a daily series."""
import numpy as np
import pandas as pd

REQUIRED = ['date', 'store', 'product', 'units']

def demo_data(seed=42, days=550):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2024-01-01', periods=days, freq='D')
    rows = []
    t = np.arange(days)
    for store, scale in [('Store A', 1.0), ('Store B', .75)]:
        for product, base in [('Coffee', 40), ('Rice', 65), ('Shampoo', 25)]:
            mean = scale * (base + .035*t + .17*base*np.sin(2*np.pi*t/7 - 1) + .13*base*np.sin(2*np.pi*t/365))
            for date, units in zip(dates, rng.poisson(np.maximum(mean, 1))):
                rows.append((date, store, product, int(units)))
    return pd.DataFrame(rows, columns=REQUIRED)

def validate_data(df):
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    df = df[REQUIRED].copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.normalize()
    df['units'] = pd.to_numeric(df['units'], errors='coerce')
    if df.isna().any().any() or not np.isfinite(df['units']).all() or (df['units'] < 0).any():
        raise ValueError('Dates, identifiers and finite nonnegative units are required.')
    for col in ['store','product']:
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == '').any():
            raise ValueError('Store and product identifiers cannot be empty.')
    if df.empty:
        raise ValueError('No data found.')
    if df.duplicated(['date','store','product']).any():
        raise ValueError('Duplicate store/product/date rows. Aggregate transactions to daily totals first.')
    return df.sort_values(['store','product','date']).reset_index(drop=True)

def daily_series(df, store, product):
    rows = df[(df.store == store) & (df['product'] == product)]
    if rows.empty:
        raise ValueError('No matching series.')
    y = rows.set_index('date')['units'].sort_index().asfreq('D')
    if y.isna().any():
        raise ValueError('Missing calendar days. Supply explicit zeroes only for confirmed zero-sales days.')
    return y.astype(float)
