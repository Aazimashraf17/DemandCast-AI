"""Recursive forecasts, rolling-origin selection, and untouched final holdout."""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

MODELS = ('Seasonal naive', 'Ridge regression', 'Random forest', 'XGBoost', 'SARIMA')
LAGS = (1, 7, 14, 28)

def features(history, date):
    h = np.asarray(history, dtype=float)
    return [*[h[-k] for k in LAGS], h[-7:].mean(), h[-28:].mean(),
            np.sin(2*np.pi*date.dayofweek/7), np.cos(2*np.pi*date.dayofweek/7),
            np.sin(2*np.pi*date.dayofyear/365.25), np.cos(2*np.pi*date.dayofyear/365.25)]

def predict(y, horizon, name):
    if name not in MODELS or horizon < 1 or len(y) < 56:
        raise ValueError('Invalid model, horizon or insufficient history (56 days minimum).')
    history = y.astype(float).tolist()
    dates = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    if name == 'SARIMA':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = SARIMAX(y.asfreq('D'), order=(1,0,1), seasonal_order=(1,1,0,7),
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=80)
        if not fit.mle_retvals.get('converged', False):
            raise ValueError('SARIMA did not converge')
        values = np.asarray(fit.forecast(horizon))
        if not np.isfinite(values).all(): raise ValueError('Nonfinite SARIMA prediction')
        return pd.Series(np.maximum(0, values), index=dates, name='forecast')
    models = {'Ridge regression': lambda: make_pipeline(StandardScaler(), Ridge(alpha=5)),
              'Random forest': lambda: RandomForestRegressor(n_estimators=100,min_samples_leaf=4,random_state=42,n_jobs=1),
              'XGBoost': lambda: XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,random_state=42,n_jobs=1,objective='reg:squarederror')}
    model = None
    if name != 'Seasonal naive':
        model = models[name]()
        X = [features(history[:i], y.index[i]) for i in range(max(LAGS), len(y))]
        model.fit(X, history[max(LAGS):])
    predictions = []
    for date in dates:
        value = history[-7] if model is None else model.predict([features(history, date)])[0]
        value = max(0., float(value)); predictions.append(value); history.append(value)
    return pd.Series(predictions, index=dates, name='forecast')

def metrics(actual, forecast, train=None):
    a, f = np.asarray(actual), np.asarray(forecast)
    e = a-f; abs_e = np.abs(e); denom = np.abs(a)+np.abs(f)
    scale = np.mean(np.abs(np.diff(np.asarray(train), n=1))) if train is not None and len(train)>1 else 0
    if train is not None and len(train)>7:
        t=np.asarray(train); scale=np.mean(np.abs(t[7:]-t[:-7]))
    return {'MAE':float(abs_e.mean()), 'RMSE':float(np.sqrt(np.mean(e**2))),
            'WAPE (%)':float(100*abs_e.sum()/np.abs(a).sum()) if np.abs(a).sum() else np.nan,
            'sMAPE (%)':float(200*np.mean(np.divide(abs_e,denom,out=np.zeros_like(abs_e,dtype=float),where=denom!=0))),
            'MASE':float(abs_e.mean()/scale) if scale>0 else np.nan,
            'Bias (forecast-actual)':float(-e.mean())}

def evaluate(y, horizon=14, folds=3, models=MODELS):
    if not 1<=horizon<=60 or folds<1 or len(y)<56+2*horizon:
        raise ValueError(f'Need at least {56+2*horizon} consecutive daily observations for this horizon.')
    folds=min(folds,(len(y)-56)//horizon-1)
    test=y.iloc[-horizon:]; pre=y.iloc[:-horizon]; rows=[]; details=[]; errors={}
    for name in models:
        model_rows=[]; residuals=[]
        try:
            for fold in range(folds):
                end=len(pre)-(folds-1-fold)*horizon
                train=pre.iloc[:end-horizon]; val=pre.iloc[end-horizon:end]
                pred=predict(train,horizon,name)
                model_rows.append({'model':name,'fold':fold+1,'train_end':train.index[-1], 'validation_start':val.index[0],**metrics(val,pred,train)})
                residuals.extend((val-pred).tolist())
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
            errors[name]=str(exc); continue
        details.extend(model_rows)
        row=pd.DataFrame(model_rows).select_dtypes('number').drop(columns='fold').mean().to_dict()
        rows.append({'model':name,**row,'folds':folds,'residuals':residuals})
    if not rows: raise ValueError('No forecasting model succeeded.')
    ranking=sorted(rows,key=lambda r:r['MAE']); winner=None
    for row in ranking:
        try:
            test_pred=predict(pre,horizon,row['model']); winner=row; break
        except (ValueError,np.linalg.LinAlgError,RuntimeError) as exc: errors[row['model']]=str(exc)
    if winner is None: raise ValueError('All models failed during refit.')
    future=predict(y,horizon,winner['model'])
    scores=pd.DataFrame([{k:v for k,v in row.items() if k!='residuals'} for row in ranking if row['model'] not in errors])
    residuals=np.asarray(winner['residuals']); radius=float(np.quantile(np.abs(residuals),.9))
    interval=pd.DataFrame({'lower':np.maximum(0,future-radius),'forecast':future,'upper':future+radius})
    coverage=float(np.mean(np.abs(test-test_pred)<=radius))
    return {'scores':scores,'fold_scores':pd.DataFrame(details),'winner':winner['model'],'test_actual':test,'test_forecast':test_pred,
            'test_metrics':{**metrics(test,test_pred,pre),'Empirical interval coverage (%)':100*coverage},'future':future,
            'test_residuals':test-test_pred,'validation_residuals':residuals,'interval':interval,'errors':errors,'folds':folds}
