# Data used by the Phase 4A code

The primary file is the same synthetic retail panel selected in Phase 3:

- Kaggle dataset: `atomicd/retail-store-inventory-and-demand-forecasting`
- Expected local path: `data/raw/retail_store_inventory.csv`
- Expected columns include date, store, product, inventory, units sold, units ordered, price, discount, weather, promotion, competitor pricing, seasonality, epidemic, and numeric demand.

Run `python download_data.py` after installing `requirements.txt` to download the Kaggle file. Kaggle credentials may be required by `kagglehub`.

The earlier Phase 2 Google Trends data is supported as an optional file at `data/raw/google_trends.csv`. The loader merges it only when it contains a parseable date column and a numeric trend/search-interest column. If the downloaded Trends export has a different schema, the retail-only experiment remains reproducible and does not create artificial values.

Do not commit Kaggle credentials or API tokens.
