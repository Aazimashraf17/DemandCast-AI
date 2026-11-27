"""Illustrative order recommendation under an explicit cost/coverage policy."""
import math
import numpy as np
from scipy.stats import norm

def recommend(forecast, residuals, lead_time, review_days, on_hand, on_order=0, backorders=0,
              service_level=.95, unit_cost=0., budget=None):
    if lead_time < 0 or review_days < 1 or min(on_hand,on_order,backorders,unit_cost) < 0:
        raise ValueError('Invalid inventory inputs.')
    if not .5 <= service_level < 1 or (budget is not None and budget < 0):
        raise ValueError('Invalid service level or budget.')
    coverage = lead_time + review_days
    if coverage > len(forecast):
        raise ValueError('Forecast horizon must cover lead time plus review period.')
    demand = float(np.sum(np.asarray(forecast)[:coverage]))
    sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.
    safety = float(norm.ppf(service_level)*sigma*math.sqrt(coverage))
    position = on_hand + on_order - backorders
    target = math.ceil(demand+safety)
    requested = max(0, math.ceil(target-position))
    quantity = min(requested, math.floor(budget/unit_cost)) if budget is not None and unit_cost > 0 else requested
    return {'coverage_days': coverage, 'expected_demand': demand, 'safety_stock': math.ceil(safety),
            'inventory_position': position, 'target_stock': target, 'unconstrained_order': requested,
            'recommended_order': quantity, 'estimated_cost': quantity*unit_cost,
            'budget_shortfall_units': requested-quantity}


def optimize_portfolio(items, budget, capacity=None):
    """Integer linear program: minimize weighted unmet target units.

    Required columns: product, target_order, unit_cost, shortage_penalty,
    space_per_unit. Currency and space units must be consistent.
    """
    import pandas as pd
    from scipy.optimize import milp, Bounds, LinearConstraint
    cols=['product','target_order','unit_cost','shortage_penalty','space_per_unit']
    df=pd.DataFrame(items)[cols].copy()
    for col in cols[1:]: df[col]=pd.to_numeric(df[col],errors='raise')
    v=df[cols[1:]].to_numpy(dtype=float)
    if df.empty or df['product'].duplicated().any() or not np.isfinite(v).all() or (v<0).any() or not np.isfinite(budget) or budget<0 or (capacity is not None and (not np.isfinite(capacity) or capacity<0)):
        raise ValueError('Invalid portfolio inputs.')
    targets=df.target_order.to_numpy(float)
    if not np.equal(targets,np.floor(targets)).all(): raise ValueError('Targets must be whole units.')
    costs=df.unit_cost.to_numpy(float); penalty=df.shortage_penalty.to_numpy(float)
    space=df.space_per_unit.to_numpy(float)
    A=[costs]; upper=[budget]
    if capacity is not None: A.append(space); upper.append(capacity)
    res=milp(c=-penalty,integrality=np.ones(len(df)),bounds=Bounds(np.zeros(len(df)),targets),
             constraints=LinearConstraint(np.asarray(A),-np.inf,upper))
    if not res.success: raise RuntimeError(f'Optimization failed: {res.message}')
    q=np.rint(res.x).astype(int)
    df['optimized_order']=q; df['unmet_units']=targets.astype(int)-q
    df['purchase_cost']=q*costs; df['space_used']=q*space
    df['unmet_penalty']=df.unmet_units*penalty
    return df
