"""Run predictions from a saved Product Placement model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from .data import feature_matrix, load_retail_data, merge_google_trends, engineer_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="outputs/product_placement_mlp.joblib")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--trends-path", default=None)
    parser.add_argument("--output-path", default="outputs/predictions.csv")
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    frame = load_retail_data(args.data_path)
    frame = merge_google_trends(frame, args.trends_path)
    frame = engineer_features(frame, window=bundle["window"])
    X = feature_matrix(frame, bundle["feature_columns"])
    predictions = frame[["date", "store_id", "product_id", "demand"]].copy()
    predictions["predicted_class"] = bundle["model"].predict(X)
    probabilities = bundle["model"].predict_proba(X)
    predictions["probability_high"] = probabilities[:, 2]
    predictions["opportunity_score"] = (100 * probabilities[:, 2]).round(2)
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_path, index=False)
    print(f"Wrote {len(predictions):,} predictions to {args.output_path}")


if __name__ == "__main__":
    main()
