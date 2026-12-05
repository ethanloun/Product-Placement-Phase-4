"""Train and evaluate the Phase 4 Product Placement prototype.

Example:
    python -m src.train --data-path data/raw/retail_store_inventory.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .data import CLASS_NAMES, feature_matrix, prepare_data
from .model import fit_final_model, fit_logistic_baseline, score_predictions, tune_existing_mlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Product Placement demand classifier")
    parser.add_argument("--data-path", default="data/raw/retail_store_inventory.csv")
    parser.add_argument("--trends-path", default=None)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--window", type=int, default=14)
    return parser.parse_args()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prepared = prepare_data(args.data_path, args.trends_path, window=args.window)
    train = prepared.train
    validation = prepared.validation
    test = prepared.test

    X_train = feature_matrix(train, prepared.feature_columns)
    X_validation = feature_matrix(validation, prepared.feature_columns)
    X_test = feature_matrix(test, prepared.feature_columns)
    y_train, y_validation, y_test = train["demand_class"], validation["demand_class"], test["demand_class"]

    tuned = tune_existing_mlp(
        X_train,
        y_train,
        X_validation,
        y_validation,
        prepared.numeric_features,
        prepared.categorical_features,
    )

    X_train_validation = pd.concat([X_train, X_validation], ignore_index=True)
    y_train_validation = pd.concat([y_train, y_validation], ignore_index=True)
    final_model = fit_final_model(
        X_train_validation,
        y_train_validation,
        prepared.numeric_features,
        prepared.categorical_features,
        tuned.settings,
    )
    logistic = fit_logistic_baseline(
        X_train_validation,
        y_train_validation,
        prepared.numeric_features,
        prepared.categorical_features,
    )

    prediction = final_model.predict(X_test)
    baseline_prediction = logistic.predict(X_test)
    metrics = {
        "model": score_predictions(y_test, prediction),
        "logistic_baseline": score_predictions(y_test, baseline_prediction),
        "validation_macro_f1": tuned.validation_score,
        "tuned_settings": tuned.settings,
        "class_cutoffs_from_training_data": prepared.class_cutoffs,
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "date_ranges": {
            "train": [str(train["date"].min().date()), str(train["date"].max().date())],
            "validation": [str(validation["date"].min().date()), str(validation["date"].max().date())],
            "test": [str(test["date"].min().date()), str(test["date"].max().date())],
        },
    }
    write_json(output_dir / "metrics.json", metrics)
    write_json(
        output_dir / "data_summary.json",
        {
            "feature_count": len(prepared.feature_columns),
            "numeric_features": prepared.numeric_features,
            "categorical_features": prepared.categorical_features,
            "class_counts": {name: int((train["demand_class"] == index).sum()) for index, name in enumerate(CLASS_NAMES)},
        },
    )

    report = classification_report(y_test, prediction, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(output_dir / "classification_report.csv")
    pd.DataFrame(
        confusion_matrix(y_test, prediction, labels=[0, 1, 2]), index=CLASS_NAMES, columns=CLASS_NAMES
    ).to_csv(output_dir / "confusion_matrix.csv")

    predictions = test[["date", "store_id", "product_id", "demand"]].copy()
    predictions["actual_class"] = y_test.to_numpy()
    predictions["predicted_class"] = prediction
    predictions["predicted_class_name"] = [CLASS_NAMES[value] for value in prediction]
    if hasattr(final_model, "predict_proba"):
        probabilities = final_model.predict_proba(X_test)
        predictions["probability_high"] = probabilities[:, 2]
        predictions["opportunity_score"] = (100 * probabilities[:, 2]).round(2)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    mlp = final_model.named_steps["model"]
    plt.figure(figsize=(7, 4))
    plt.plot(mlp.loss_curve_)
    plt.xlabel("Iteration")
    plt.ylabel("Training loss")
    plt.title("Fine-tuned MLP training loss")
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=160)
    plt.close()

    joblib.dump(
        {
            "model": final_model,
            "feature_columns": prepared.feature_columns,
            "numeric_features": prepared.numeric_features,
            "categorical_features": prepared.categorical_features,
            "class_names": CLASS_NAMES,
            "class_cutoffs": prepared.class_cutoffs,
            "window": args.window,
        },
        output_dir / "product_placement_mlp.joblib",
    )

    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
