"""Sell-through forecast model (pipeline layer 1).

Predicts sell-through over the next H weeks per SKU x store, from the state known
up to the cutoff week. Uses WALK-FORWARD (temporal) validation to avoid leaking
the future, and compares against an explicit naive baseline.

Model choice: GradientBoostingRegressor (sklearn) — no xgboost/lightgbm
dependency, runs anywhere. The interface lets you swap the estimator without
changing the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from ..features.build_features import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    TARGET_COL,
    encode_categoricals,
)


@dataclass
class WalkForwardResult:
    """Result of a walk-forward evaluation."""

    fold_weeks: list[int]
    mae_model: list[float]
    mae_baseline: list[float]
    r2_model: list[float]

    def summary(self) -> dict[str, float]:
        return {
            "mae_model_mean": float(np.mean(self.mae_model)),
            "mae_baseline_mean": float(np.mean(self.mae_baseline)),
            "r2_model_mean": float(np.mean(self.r2_model)),
            "lift_vs_baseline_pct": float(
                100 * (1 - np.mean(self.mae_model) / np.mean(self.mae_baseline))
            ),
        }


def _baseline_prediction(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Naive baseline: mean sell-through per subcategory in the training set.

    Represents 'what an analyst would do without a model'. The model must beat it.
    """
    by_subcat = train.groupby("subcategory")[TARGET_COL].mean()
    global_mean = train[TARGET_COL].mean()
    return test["subcategory"].map(by_subcat).fillna(global_mean).to_numpy()


def make_model(random_state: int = 42) -> GradientBoostingRegressor:
    """Instantiates the estimator with conservative hyperparameters."""
    return GradientBoostingRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        random_state=random_state,
    )


def walk_forward_eval(
    frame: pd.DataFrame,
    min_train_weeks: int = 20,
    step: int = 4,
    embargo_weeks: int = 8,
) -> WalkForwardResult:
    """Evaluates the model on growing time windows (walk-forward) with EMBARGO.

    Each fold: trains on weeks [0, cut - embargo), tests on [cut, cut+step).

    The embargo is CRITICAL when the target is an H-week future window: without it,
    training rows in [cut-H, cut-1] have their target extending INTO the test window
    -> the model trains while seeing part of the future it will predict (boundary
    leakage that inflates the metric silently). embargo_weeks should equal the
    target horizon (default 8 = horizon_weeks in build_training_frame).
    """
    weeks = sorted(frame["week"].unique())
    cut_points = [w for w in weeks if w >= min_train_weeks][::step]

    fold_weeks, mae_model, mae_baseline, r2_model = [], [], [], []
    for cut in cut_points:
        train = frame[frame["week"] < cut - embargo_weeks]
        test = frame[(frame["week"] >= cut) & (frame["week"] < cut + step)]
        if len(test) < 30 or train[TARGET_COL].nunique() < 2:
            continue

        encoded = encode_categoricals(
            pd.concat([train, test], ignore_index=True), CATEGORICAL_COLS
        )
        feat_cols = [
            c
            for c in encoded.columns
            if c in FEATURE_COLS or any(c.startswith(p + "_") for p in CATEGORICAL_COLS)
        ]
        x_train = encoded.iloc[: len(train)][feat_cols]
        x_test = encoded.iloc[len(train) :][feat_cols]
        y_train = train[TARGET_COL].to_numpy()
        y_test = test[TARGET_COL].to_numpy()

        model = make_model()
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        base = _baseline_prediction(train, test)

        fold_weeks.append(int(cut))
        mae_model.append(mean_absolute_error(y_test, pred))
        mae_baseline.append(mean_absolute_error(y_test, base))
        r2_model.append(r2_score(y_test, pred))

    return WalkForwardResult(fold_weeks, mae_model, mae_baseline, r2_model)


def fit_full(frame: pd.DataFrame) -> tuple[GradientBoostingRegressor, list[str]]:
    """Trains the final model on the whole dataset; returns model + columns used."""
    encoded = encode_categoricals(frame, CATEGORICAL_COLS)
    feat_cols = [
        c
        for c in encoded.columns
        if c in FEATURE_COLS or any(c.startswith(p + "_") for p in CATEGORICAL_COLS)
    ]
    model = make_model()
    model.fit(encoded[feat_cols], frame[TARGET_COL].to_numpy())
    return model, feat_cols
