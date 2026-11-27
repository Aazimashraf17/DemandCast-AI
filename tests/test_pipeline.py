import numpy as np
import pandas as pd
import pytest
from demandcast.data import demo_data, validate_data, daily_series
from demandcast.forecast import evaluate, predict, metrics
from demandcast.inventory import recommend

def test_weekly_baseline_recursive():
    y = pd.Series(np.tile(np.arange(1,8),12),index=pd.date_range('2024-01-01',periods=84))
    assert predict(y,14,'Seasonal naive').tolist() == list(range(1,8))*2
    assert metrics([0,0],[0,0])['MAE']==0
    assert np.isnan(metrics([0,0],[0,0])['WAPE (%)'])

def test_validation_and_missing_days():
    df = demo_data(days=90)
    with pytest.raises(ValueError): validate_data(pd.concat([df,df.iloc[:1]]))
    with pytest.raises(ValueError): daily_series(validate_data(df.drop(1)), 'Store A','Coffee')

def test_pipeline_chronology():
    y = daily_series(validate_data(demo_data(days=160)),'Store A','Coffee')
    r = evaluate(y,7)
    assert r['winner'] == r['scores'].iloc[0]['model']
    assert r['test_actual'].index.equals(y.index[-7:])
    assert r['test_forecast'].index.equals(r['test_actual'].index)
    assert r['future'].index[0] == y.index[-1]+pd.Timedelta(days=1)
    assert (r['future']>=0).all()

def test_budget_and_horizon():
    r = recommend([10]*10,[0,0],3,7,20,unit_cost=5,budget=100)
    assert r['unconstrained_order']==80 and r['recommended_order']==20
    with pytest.raises(ValueError): recommend([10]*3,[0,0],3,7,20)

def test_portfolio_integer_budget_capacity():
    from demandcast.inventory import optimize_portfolio
    data=[dict(product='A',target_order=10,unit_cost=5,shortage_penalty=10,space_per_unit=1),dict(product='B',target_order=10,unit_cost=5,shortage_penalty=1,space_per_unit=1)]
    r=optimize_portfolio(data,25,4)
    assert r.optimized_order.tolist()==[4,0]
    assert r.purchase_cost.sum()<=25 and r.space_used.sum()<=4
    assert optimize_portfolio(data,0).optimized_order.sum()==0

def test_retail_adapter():
    from demandcast.retail import aggregate_transactions
    raw=pd.DataFrame({'InvoiceNo':['1','2','C3','4'],'StockCode':['12345']*4,'Quantity':[5,3,-1,99],'InvoiceDate':['2011-01-01','2011-01-03','2011-01-03','2011-01-03'],'UnitPrice':[2]*4,'Country':['United Kingdom']*3+['France']})
    r=aggregate_transactions(raw)
    assert r.units.tolist()==[5,0,3]

def test_rolling_folds_and_interval():
    y=daily_series(validate_data(demo_data(days=150)),'Store A','Coffee')
    r=evaluate(y,7,models=('Seasonal naive','Ridge regression'))
    assert r['folds']==3
    assert (r['fold_scores'].train_end<r['fold_scores'].validation_start).all()
    assert (r['fold_scores'].validation_start<r['test_actual'].index[0]).all()
    assert (r['interval'].lower<=r['future']).all() and (r['interval'].upper>=r['future']).all()
