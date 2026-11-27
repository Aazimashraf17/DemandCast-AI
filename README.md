# DemandCast AI v2

**Retail demand forecasting and constrained inventory decision support.**

A Python portfolio project combining machine learning, statistical time series, and operations research. It estimates future observed sales, evaluates forecasting models using chronological splits, and allocates purchasing resources across products under budget and storage limits.

## Quick start (Python 3.11 or 3.12)

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python run_demo.py
streamlit run app.py
```

On Apple Silicon, if XGBoost reports a missing OpenMP runtime, install it with `brew install libomp` and retry. The dashboard runs at http://localhost:8501. The application is implemented and syntax-checked; this release was tested via the Python pipeline, not the live Streamlit UI.

## Features

- Daily store/product forecasting with seasonal naive, Ridge, random forest, XGBoost and weekly SARIMA.
- Lag/rolling mean features constructed only from known history or preceding predictions.
- Up to three expanding-window validation folds, final chronological holdout, MAE, RMSE, WAPE, sMAPE, seasonal MASE, and signed bias. Zero denominators are handled explicitly.
- Approximate empirical 90% error band based on validation errors, and held-out coverage measurement. It is not a guaranteed 90% predictive interval.
- Single-product safety-stock planning and multi-product integer linear optimization under shared budget and warehouse capacity.
- Streamlit tabs for forecasts, sales analytics, model evaluation, inventory recommendations and portfolio optimization; CSV outputs.
- UCI Online Retail ingestion, sample data, tests, CI workflow and Docker configuration.

## Dataset and reproducibility

The bundled `data/sample_sales.csv` has **3,300 synthetic daily observations** (two stores, three products, 550 days each). No actual retailer is represented. Recreate it with `demandcast.data.demo_data()`.

**Real dataset:** Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. [Dataset page](https://archive.ics.uci.edu/dataset/352/online+retail). Licensed CC BY 4.0. The source contains 541,909 transactions from a UK online retailer dated December 2010–December 2011.

```bash
python -m demandcast.retail
python run_demo.py --input data/real_sales.csv --max-series 3 --horizon 14
```

If automatic download fails, download the official ZIP from the dataset page and run:

```bash
python -m demandcast.retail --input ~/Downloads/online+retail.zip
```

The importer accepts ZIP, Excel or transaction CSV. It filters UK transactions, cancellations, nonpositive quantities/prices and non-product codes; selects high-volume products using the first 90 calendar days only; aggregates positive sales by date and stock code; fills days without qualifying transactions as zero observed sales; drops all customer identifiers. The store field represents the UK online channel, not physical store locations. Zero observed sales do not imply zero true demand; closures, stockouts and missing records are not observable. No deduplication is performed because identical lines may represent legitimate sales. Raw data are excluded from the repository. The adapter was unit-tested with a small constructed transaction fixture. The upstream real workbook could not be downloaded in the build environment, so **real-data benchmark results are not yet available**.

For other datasets, supply daily `date,store,product,units` columns with no duplicate or missing calendar dates. Upload via the dashboard or run `python run_demo.py --input path/to/daily.csv`. Importer assumptions do not apply to arbitrary uploaded files.

## Evaluation methodology

For horizon H, the last H days are held out. Up to three preceding nonoverlapping H-day blocks form validation folds, with expanding training history. Each forecast is recursive for machine learning (no future true lag values). Rank models by mean validation MAE, refit on pre-test data, evaluate on the holdout, and refit on full history for deployment. A model that fails to converge or fit is reported/excluded, not silently replaced. The future forecast is relative to the last date in the source, not today's date. The empirical band pools the selected model's validation residuals; the same residuals support the approximate stock policy.

### Measured demo results (14-day horizon, 3 folds)

| Product / Store A | Selected model | Holdout MAE | Holdout WAPE | Empirical interval coverage |
|---|---|---:|---:|---:|
| Coffee | Ridge | 5.45 | 9.20% | 92.86% |
| Rice | Ridge | 7.18 | 8.34% | 100.00% |
| Shampoo | XGBoost | 5.65 | 13.48% | 85.71% |

These are actual outputs of the synthetic demonstration, not generalization evidence on actual retail data. All five models were evaluated for each of these three series. See `outputs/demo/` for all scores, folds, test metrics, forecasts, and inventory allocations. Other products can be tested with `--max-series 6`.

## Mathematical optimization

For each product i, let T_i be desired order units after stock and safety stock adjustments, c_i purchase cost, s_i storage per unit and p_i shortage penalty weight. Choose integer q_i:

```
minimize  sum_i p_i (T_i - q_i)
subject to sum_i c_i q_i <= budget
           sum_i s_i q_i <= capacity (optional)
           0 <= q_i <= T_i, q_i integer
```

SciPy's HiGHS MILP solver returns the constrained allocation. Equal penalties/costs can produce multiple equally optimal solutions, including concentrating stock in one item. Adjust penalties based on business priorities; edit target orders to reflect inventory positions. This is a weighted unmet-target minimization model, not a validated profit maximization or a guaranteed fill rate. Costs, penalties, budgets, on-hand stock and storage limits in the demo are assumptions, not measured retailer inputs. Safety stock assumes independent, approximately stable normal daily errors; validate these assumptions before operational use.

## Deploy

### Streamlit Community Cloud

1. Create a repository named `DemandCast-AI` on GitHub and push this directory (not the enclosing ZIP). Do not include raw data, private data or secrets.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select the repository, branch `main`, entry point `app.py`, and Python 3.12 if offered.
4. Deploy and inspect the build logs. The app uses bundled synthetic data by default; upload UCI or a daily CSV in the dashboard. This avoids reliance on external downloads during startup.

### Docker (optional)

```bash
docker build -t demandcast .
docker run --rm -p 8501:8501 demandcast
```

### GitHub publication (first push)

```bash
git init
git add .
git commit -m "Release DemandCast AI v2"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/DemandCast-AI.git
git push -u origin main
```

Create an empty GitHub repository first, and authenticate with your own account. The GitHub Actions workflow runs tests on pushes and pull requests. Neither remote publication nor cloud deployment has been performed or verified in this build. Docker is provided but was not built here.

## Limitations and next steps

Historical sales are a proxy for demand; no stockout, pricing, promotions or supply-chain measurements are used. The fixed SARIMA specification is not tuned. The current portfolio optimization does not model probabilistic supplier delays, supplier minimums or perishable inventory. No real-data accuracy claims are made before running the real-data benchmark. Synthetic data and code are suitable for reproducible demonstration, not production purchasing decisions.
