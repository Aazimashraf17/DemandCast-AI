import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from demandcast.data import demo_data, validate_data, daily_series
from demandcast.forecast import evaluate
from demandcast.inventory import recommend, optimize_portfolio
from pathlib import Path
from demandcast.retail import aggregate_transactions

st.set_page_config(page_title='DemandCast AI', page_icon='📈', layout='wide')
st.title('DemandCast AI')
st.caption('Retail demand forecasting • model evaluation • inventory planning')
with st.sidebar:
    st.header('Data & settings')
    uploaded = st.file_uploader('Upload daily sales CSV or UCI transactions CSV/XLSX', type=['csv','xlsx'])
    use_real = st.checkbox('Use locally imported UCI data', disabled=not Path('data/real_sales.csv').exists())
    st.download_button('Download sample CSV', demo_data().to_csv(index=False), 'sample_sales.csv', 'text/csv')
try:
    if uploaded is not None:
        raw = pd.read_excel(uploaded) if uploaded.name.lower().endswith('.xlsx') else pd.read_csv(uploaded, encoding='latin1')
        df = aggregate_transactions(raw) if 'InvoiceNo' in raw else validate_data(raw)
    else:
        df = validate_data(pd.read_csv('data/real_sales.csv')) if use_real else validate_data(demo_data())
    if uploaded is None and not use_real:
        st.info('Using reproducible synthetic demonstration data, not actual retailer results.')
    with st.sidebar:
        store = st.selectbox('Store', sorted(df.store.unique()))
        product = st.selectbox('Product', sorted(df.loc[df.store==store,'product'].unique()))
        horizon = st.slider('Forecast horizon (days)', 7, 60, 14)
    fingerprint = int(pd.util.hash_pandas_object(df,index=False).sum())
    y = daily_series(df, store, product)
    @st.cache_data(show_spinner=False)
    def run(series, days):
        return evaluate(series, days)
    with st.spinner('Training and evaluating models…'):
        result = run(y, horizon)
except (ValueError, TypeError, pd.errors.ParserError) as e:
    st.error(str(e)); st.stop()

c1,c2,c3,c4 = st.columns(4)
c1.metric('Forecast demand (units)', f'{result["future"].sum():,.0f}')
c2.metric('Selected model', result['winner'])
c3.metric('Test MAE (units)', f'{result["test_metrics"]["MAE"]:.2f}')
wape = result['test_metrics']['WAPE (%)']
c4.metric('Test WAPE', f'{wape:.1f}%' if pd.notna(wape) else 'N/A')
forecast_tab, analytics_tab, models_tab, inventory_tab, portfolio_tab = st.tabs(['Forecast','Sales analytics','Model evaluation','Inventory planning','Portfolio optimization'])
with forecast_tab:
    fig = go.Figure()
    fig.add_scatter(x=y.index[-120:], y=y.iloc[-120:], name='Historical actual')
    fig.add_scatter(x=result['interval'].index,y=result['interval']['lower'],line=dict(width=0),showlegend=False)
    fig.add_scatter(x=result['interval'].index,y=result['interval']['upper'],line=dict(width=0),fill='tonexty',name='Approx. 90% empirical band')
    fig.add_scatter(x=result['future'].index, y=result['future'], name='Future forecast', line=dict(dash='dash'))
    fig.update_layout(title='Daily units sold and forecast', xaxis_title='Date', yaxis_title='Units', hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)
    forecast_df = result['interval'].rename_axis('date').reset_index()
    st.caption('Band uses validation absolute errors; coverage is not guaranteed.')
    st.dataframe(forecast_df, hide_index=True)
    st.download_button('Export forecast CSV', forecast_df.to_csv(index=False), 'forecast.csv', 'text/csv')
with analytics_tab:
    st.subheader('Monthly units sold')
    st.line_chart(y.resample('MS').sum())
    st.subheader('Average units sold by weekday')
    weekdays = y.groupby(y.index.dayofweek).mean().reindex(range(7))
    weekdays.index = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    st.bar_chart(weekdays)
    st.caption('First and last months may be partial. Sales may understate demand when stockouts occur.')
with models_tab:
    st.subheader('Validation comparison (lower error is better)')
    st.dataframe(result['scores'], hide_index=True)
    st.caption(f'Models are ranked by mean MAE across {result["folds"]} rolling-origin validation folds. Final test is untouched during selection.')
    st.dataframe(result['fold_scores'],hide_index=True)
    if result['errors']: st.warning(str(result['errors']))
    st.subheader('Held-out test: selected model')
    st.line_chart(pd.concat([result['test_actual'].rename('Actual'),result['test_forecast'].rename('Forecast')],axis=1))
    st.write(pd.DataFrame([result['test_metrics']]))
with inventory_tab:
    st.subheader('Order recommendation')
    c1,c2 = st.columns(2)
    lead = c1.number_input('Lead time (days)', 0, horizon-1, min(3,horizon-1))
    review = c2.number_input('Review period (days)', 1, horizon, min(7,horizon))
    stock = c1.number_input('Units on hand', min_value=0, value=100)
    on_order = c2.number_input('Units already ordered', min_value=0, value=0)
    backorders = c1.number_input('Backordered units', min_value=0, value=0)
    service = c2.slider('Target service level (%)', 50, 99, 95)
    cost = c1.number_input('Unit purchase cost (₹)', min_value=0., value=50.)
    use_budget = c2.checkbox('Apply purchasing budget')
    budget = c2.number_input('Budget (₹)', min_value=0., value=10000.) if use_budget else None
    try:
        order = recommend(result['future'], result['validation_residuals'], lead, review, stock, on_order, backorders, service/100, cost, budget)
        a,b,c = st.columns(3)
        a.metric('Recommended order', f'{order["recommended_order"]:,} units')
        b.metric('Safety stock', f'{order["safety_stock"]:,} units')
        c.metric('Purchase cost', f'₹{order["estimated_cost"]:,.2f}')
        st.dataframe(pd.DataFrame([order]), hide_index=True)
        if order['budget_shortfall_units']:
            st.warning('Budget prevents the target order quantity; the requested service level may not be achieved.')
        st.download_button('Export inventory plan', pd.DataFrame([order]).to_csv(index=False), 'inventory_plan.csv', 'text/csv')
    except ValueError as e:
        st.warning(str(e))
    st.caption('Approximate safety stock assumes independent, normally distributed, stable daily forecast errors. It is not a guaranteed service level or a profit-maximizing optimization.')

with portfolio_tab:
    st.subheader('Multi-product integer optimization')
    st.caption('Edit purchase costs, stock and penalty weights. All currency amounts are user-provided scenarios, not historical retailer costs.')
    chosen = st.multiselect('Products at selected store', sorted(df.loc[df.store==store,'product'].unique()), default=[product], max_selections=10)
    @st.cache_data(show_spinner=False)
    def portfolio_inputs(frame, location, products, days):
        records=[]
        for item in products:
            r=evaluate(daily_series(frame,location,item),days)
            target=recommend(r['future'],r['validation_residuals'],0,days,0)['target_stock']
            records.append({'product':item,'target_order':target,'unit_cost':50.,'shortage_penalty':2.,'space_per_unit':1.})
        return pd.DataFrame(records)
    if chosen and st.button('Calculate forecast-based targets'):
        try:
            st.session_state['portfolio'] = (fingerprint,store,tuple(chosen),horizon,portfolio_inputs(df,store,tuple(chosen),horizon))
        except ValueError as exc: st.error(str(exc))
    saved=st.session_state.get('portfolio')
    if saved is not None and saved[:4]==(fingerprint,store,tuple(chosen),horizon):
        edited=st.data_editor(saved[4],hide_index=True,disabled=['product'],key=f'portfolio_{fingerprint}_{store}_{chosen}_{horizon}')
        total_budget=st.number_input('Total purchasing budget',min_value=0.,value=10000.)
        max_space=st.number_input('Available storage capacity',min_value=0.,value=1000.)
        try:
            plan=optimize_portfolio(edited,total_budget,max_space)
            st.metric('Total purchase cost',f"{plan.purchase_cost.sum():,.2f}")
            st.dataframe(plan,hide_index=True)
            st.download_button('Export optimized portfolio',plan.to_csv(index=False),'portfolio.csv','text/csv')
        except (ValueError,RuntimeError) as exc: st.error(str(exc))
