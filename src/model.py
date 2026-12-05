"""Existing-model tuning and evaluation for Product Placement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class TunedModel:
    pipeline: Pipeline
    settings: dict
    validation_score: float


def make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _build_pipeline(numeric_features, categorical_features, settings):
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            (
                "model",
                MLPClassifier(
                    # This is the existing scikit-learn neural-network implementation.
                    # The project tunes its architecture instead of implementing a network manually.
                    hidden_layer_sizes=settings["hidden_layer_sizes"],
                    alpha=settings["alpha"],
                    learning_rate_init=settings["learning_rate_init"],
                    batch_size=settings["batch_size"],
                    max_iter=180,
                    early_stopping=True,
                    validation_fraction=0.12,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]
    )


def tune_existing_mlp(X_train, y_train, X_validation, y_validation, numeric_features, categorical_features) -> TunedModel:
    """Tune a standard, existing MLP implementation using the validation period."""
    candidates = [
        {"hidden_layer_sizes": (64, 32), "alpha": 1e-4, "learning_rate_init": 1e-3, "batch_size": 256},
        {"hidden_layer_sizes": (128, 64), "alpha": 1e-4, "learning_rate_init": 5e-4, "batch_size": 256},
        {"hidden_layer_sizes": (128, 64, 32), "alpha": 1e-3, "learning_rate_init": 5e-4, "batch_size": 256},
        {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "learning_rate_init": 5e-4, "batch_size": 128},
    ]
    best = None
    for settings in candidates:
        pipeline = _build_pipeline(numeric_features, categorical_features, settings)
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_validation)
        score = float(f1_score(y_validation, prediction, average="macro"))
        if best is None or score > best.validation_score:
            best = TunedModel(pipeline=pipeline, settings=settings, validation_score=score)
    assert best is not None
    return best


def fit_final_model(X_train_validation, y_train_validation, numeric_features, categorical_features, settings):
    pipeline = _build_pipeline(numeric_features, categorical_features, settings)
    pipeline.fit(X_train_validation, y_train_validation)
    return pipeline


def fit_logistic_baseline(X_train_validation, y_train_validation, numeric_features, categorical_features):
    pipeline = Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipeline.fit(X_train_validation, y_train_validation)
    return pipeline


def score_predictions(y_true, prediction) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
    }
