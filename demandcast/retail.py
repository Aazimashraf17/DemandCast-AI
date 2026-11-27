"""UCI Online Retail adapter. No customer identifiers are retained."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import argparse
import pandas as pd
from .data import validate_data
URL='https://archive.ics.uci.edu/static/public/352/online+retail.zip'

def aggregate_transactions(raw, top=10, selection_days=90):
    required=['InvoiceNo','StockCode','Quantity','InvoiceDate','UnitPrice','Country']
    if not set(required).issubset(raw): raise ValueError('Missing UCI transaction columns.')
    d=raw[required].copy(); d['date']=pd.to_datetime(d.InvoiceDate,errors='coerce').dt.normalize()
    d['Quantity']=pd.to_numeric(d.Quantity,errors='coerce'); d['UnitPrice']=pd.to_numeric(d.UnitPrice,errors='coerce')
    d=d.dropna(subset=['date','InvoiceNo','StockCode','Quantity','UnitPrice'])
    d=d[(d.Country=='United Kingdom') & (~d.InvoiceNo.astype(str).str.upper().str.startswith('C')) & (d.Quantity>0)&(d.UnitPrice>0)]
    d['product']=d.StockCode.astype(str); d=d[d['product'].str.fullmatch(r'\d{5}[A-Za-z]?')]
    if d.empty: raise ValueError('No valid UK product transactions.')
    dates=pd.date_range(d.date.min(),d.date.max(),freq='D')
    # Choose products only using the first 90 days, not the holdout.
    early=d[d.date<dates[0]+pd.Timedelta(days=selection_days)]
    products=early.groupby('product').Quantity.sum().nlargest(top).index
    grid=pd.MultiIndex.from_product([dates,products],names=['date','product'])
    totals=d[d['product'].isin(products)].groupby(['date','product']).Quantity.sum().reindex(grid,fill_value=0).rename('units').reset_index()
    totals['store']='UK online channel'
    return validate_data(totals)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path); p.add_argument('--output',type=Path,default=Path('data/real_sales.csv')); p.add_argument('--top',type=int,default=10); args=p.parse_args()
    path=args.input
    if path is None:
        path=Path('data/raw/online_retail.zip'); path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists(): urlretrieve(URL,path)
    if path.suffix.lower()=='.zip':
        with ZipFile(path) as z:
            name=next(n for n in z.namelist() if n.lower().endswith('.xlsx'))
            with z.open(name) as f: raw=pd.read_excel(f)
    elif path.suffix.lower()=='.xlsx': raw=pd.read_excel(path)
    else: raw=pd.read_csv(path,encoding='latin1')
    d=aggregate_transactions(raw,top=args.top); args.output.parent.mkdir(parents=True,exist_ok=True); d.to_csv(args.output,index=False)
    print(f'Wrote {len(d)} daily rows to {args.output}')
if __name__=='__main__': main()
