"""XGBoost on segment features, evaluated per segment and per performance.

A performance's prediction is the class with the highest mean log-probability over its
evaluation segments. Classes are weighted ``balanced`` on train and val, so a pianist
with twice the recordings does not dominate the loss.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from pianist_id import evaluation as ev
from pianist_id.evaluation import (ExperimentResult, aggregate_by_performance,  # noqa: F401
                                   summarize_runs)


def train_xgb(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
              params: dict[str, Any], seed: int) -> XGBClassifier:
    model = XGBClassifier(**params, objective="multi:softprob", random_state=seed)
    model.fit(X_train, y_train,
              sample_weight=compute_sample_weight("balanced", y_train),
              eval_set=[(X_val, y_val)],
              sample_weight_eval_set=[compute_sample_weight("balanced", y_val)],
              verbose=False)
    return model


def gain_importance(model: XGBClassifier, feature_names: list[str],
                    at_best: bool = False) -> pd.Series:
    """Total gain per feature (0 for features never used in a split).

    ``at_best=False`` counts every boosting round, including the ``early_stopping_rounds``
    rounds after the best one (the progress-report figure). ``at_best=True`` counts only
    the rounds the model predicts with (D-022).
    """
    booster = model.get_booster()
    if at_best:
        booster = booster[: model.best_iteration + 1]
    scores = booster.get_score(importance_type="total_gain")
    return pd.Series({name: scores.get(f"f{i}", 0.0) for i, name in enumerate(feature_names)})


def group_importance(importance: pd.Series, groups: dict[str, str]) -> pd.Series:
    """Feature importances summed per group, as a share of the total."""
    summed = importance.groupby(importance.index.map(groups)).sum()
    return (summed / summed.sum()).sort_values(ascending=False)


def fit_and_score_val(prep: ev.Prepared, feature_names: list[str], params: dict[str, Any],
                      seed: int) -> tuple[XGBClassifier, dict[str, float]]:
    """Fit with early stopping on val and return val metrics only (never reads test)."""
    model = train_xgb(prep.X("train", feature_names), prep.y("train"),
                      prep.X("val", feature_names), prep.y("val"), params, seed)
    val = ev.evaluate(model.predict_proba(prep.X("val", feature_names)), prep.parts["val"],
                      prep.classes, prep.majority_class)
    metrics = {f"val_{k}": v for k, v in val.metrics.items() if k not in ("chance",)}
    metrics["best_iteration"] = int(model.best_iteration)
    return model, metrics


def run_experiment(features: pd.DataFrame, split_df: pd.DataFrame, feature_names: list[str],
                   params: dict[str, Any], seed: int, hop_train_s: float,
                   hop_eval_s: float, importance_at_best: bool = False) -> ExperimentResult:
    """Train on the train split, early-stop on val, evaluate on test.

    ``features`` has one row per segment (``perf_id``, ``start_s``, features); val and
    test keep only the segments on the evaluation hop grid.
    """
    prep = ev.prepare(features, split_df, hop_train_s, hop_eval_s)
    model, val_metrics = fit_and_score_val(prep, feature_names, params, seed)
    test = ev.evaluate(model.predict_proba(prep.X("test", feature_names)), prep.parts["test"],
                       prep.classes, prep.majority_class)
    metrics = {
        **{k: test.metrics[k] for k in ("seg_acc", "seg_macro_f1", "perf_acc",
                                        "perf_macro_f1", "chance")},
        "best_iteration": val_metrics.pop("best_iteration"),
        **{f"n_seg_{k}": int(len(v)) for k, v in prep.parts.items()},
        "n_perf_test": int(len(test.perf_predictions)),
        "majority_rate": test.metrics["majority_rate"],
        **val_metrics,
    }
    return ExperimentResult(metrics=metrics, classes=prep.classes,
                            perf_predictions=test.perf_predictions, confusion=test.confusion,
                            feature_importance=gain_importance(model, feature_names,
                                                               importance_at_best),
                            model=model)


def per_class_f1(result: ExperimentResult) -> pd.Series:
    return ev.per_class_f1(result.perf_predictions, result.classes)
