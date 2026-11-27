"""Evaluate a sample or imported real retail dataset, and export reproducible results."""
import argparse
from pathlib import Path
import pandas as pd
from demandcast.data import demo_data, daily_series, validate_data
from demandcast.forecast import evaluate
from demandcast.inventory import recommend, optimize_portfolio

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path); p.add_argument('--horizon',type=int,default=14); p.add_argument('--max-series',type=int,default=3); p.add_argument('--output',type=Path); args=p.parse_args()
    out=args.output or Path('outputs/real' if args.input else 'outputs/demo'); out.mkdir(parents=True,exist_ok=True)
    df=validate_data(pd.read_csv(args.input) if args.input else demo_data()); scores=[]; folds=[]; tests=[]; forecasts=[]; items=[]
    for (store,product),_ in list(df.groupby(['store','product']))[:args.max_series]:
        r=evaluate(daily_series(df,store,product),args.horizon)
        ident={'store':store,'product':product}; scores.append(r['scores'].assign(**ident)); folds.append(r['fold_scores'].assign(**ident)); tests.append({**ident,'model':r['winner'],**r['test_metrics']}); forecasts.append(r['interval'].rename_axis('date').reset_index().assign(**ident));
        target=recommend(r['future'],r['validation_residuals'],0,args.horizon,100)['unconstrained_order']; items.append({'product':f'{store} / {product}','target_order':target,'unit_cost':50,'shortage_penalty':2,'space_per_unit':1})
        if r['errors']: print('Model failures:',ident,r['errors'])
    for name,table in [('validation_scores',pd.concat(scores)),('rolling_folds',pd.concat(folds)),('test_metrics',pd.DataFrame(tests)),('forecast',pd.concat(forecasts)),('portfolio',optimize_portfolio(items,30000,500))]: table.to_csv(out/f'{name}.csv',index=False)
    print(pd.DataFrame(tests).to_string(index=False)); print('Outputs:',out)
if __name__=='__main__': main()
