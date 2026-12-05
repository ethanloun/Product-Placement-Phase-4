# Product Placement — Phase 4A Code

This is the reproducible code for the Product Placement prototype from Phases 1–3. It predicts low, medium, or high demand for a store-product observation and produces an opportunity score based on the model's probability of high demand.

## Model choice

The primary model is scikit-learn's existing `MLPClassifier`, a multilayer neural network. The project does not implement a neural network from scratch. Instead, it tunes an existing model implementation by comparing hidden-layer sizes, regularization, learning rate, and batch size on the chronological validation period. Logistic regression is included as a baseline.

The inputs are leakage-safe daily history features: lagged demand and sales variables, rolling averages, current inventory/price/promotion context, categorical store and product fields, and calendar features. Current-day `Demand`, `Units_Sold`, `Revenue`, and `Demand Forecast` are excluded from the predictors.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python download_data.py
```

## Run training

```bash
python -m src.train --data-path data/raw/retail_store_inventory.csv --output-dir outputs
```

## Expected outputs

The `outputs/` directory contains:

- `product_placement_mlp.joblib` — saved preprocessing pipeline and tuned model
- `metrics.json` — macro-F1, balanced accuracy, split sizes, dates, and settings
- `classification_report.csv` and `confusion_matrix.csv`
- `test_predictions.csv` — test predictions and probability-based opportunity score
- `training_loss.png` — training-loss plot
- `data_summary.json` — feature and class-count summary

To score another compatible CSV after training:

```bash
python -m src.predict --model-path outputs/product_placement_mlp.joblib --data-path data/raw/retail_store_inventory.csv --output-path outputs/predictions.csv
```

## Reproducibility notes

- Random seeds are fixed at 42.
- Preprocessing is fitted inside the saved scikit-learn pipeline.
- Categorical levels use one-hot encoding with unknown-category handling.
- Numeric missing values use median imputation fitted on training data.
- The test period is later than the training and validation periods.
- The Kaggle retail data are synthetic, so the opportunity score is decision support rather than a guarantee of business success.
