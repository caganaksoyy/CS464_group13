"""Cheap reference models on the segment features: majority class and logistic regression.

Both go through the same :mod:`pianist_id.evaluation` path as XGBoost (same segments,
evaluation grid and log-probability aggregation). Logistic regression imputes missing
features with the training median and standardises them; both steps are fitted on the
training segments only. ``C`` is chosen on validation performance macro-F1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pianist_id import evaluation as ev


def run_majority(segments: pd.DataFrame, split_df: pd.DataFrame, hop_train_s: float,
                 hop_eval_s: float) -> ev.ExperimentResult:
    """Always predict the most frequent training pianist (by performances)."""
    prep = ev.prepare(segments, split_df, hop_train_s, hop_eval_s)
    k, maj = len(prep.classes), prep.majority_class
    val = ev.evaluate(ev.majority_proba(len(prep.parts["val"]), k, maj), prep.parts["val"],
                      prep.classes, maj)
    test = ev.evaluate(ev.majority_proba(len(prep.parts["test"]), k, maj),
                       prep.parts["test"], prep.classes, maj)
    return ev.ExperimentResult(metrics=ev.result_metrics(prep, test, val), classes=prep.classes,
                               perf_predictions=test.perf_predictions,
                               confusion=test.confusion)


def _finite(X: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(X), X, np.nan)


def make_logreg(C: float, seed: int, max_iter: int = 2000):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter,
                                            random_state=seed))


def run_logreg(features: pd.DataFrame, split_df: pd.DataFrame, feature_names: list[str],
               C_grid: list[float], seed: int, hop_train_s: float, hop_eval_s: float,
               max_iter: int = 2000) -> ev.ExperimentResult:
    """Fit one model per ``C`` on train, keep the best on val perf macro-F1, test once."""
    prep = ev.prepare(features, split_df, hop_train_s, hop_eval_s)
    X = {p: _finite(prep.X(p, feature_names)) for p in ev.PART_NAMES}
    best = None
    val_scores = {}
    for C in C_grid:
        model = make_logreg(C, seed, max_iter).fit(X["train"], prep.y("train"))
        val = ev.evaluate(model.predict_proba(X["val"]), prep.parts["val"], prep.classes,
                          prep.majority_class)
        val_scores[C] = val.metrics["perf_macro_f1"]
        if best is None or val.metrics["perf_macro_f1"] > best[2].metrics["perf_macro_f1"]:
            best = (C, model, val)
    C, model, val = best
    test = ev.evaluate(model.predict_proba(X["test"]), prep.parts["test"], prep.classes,
                       prep.majority_class)
    metrics = {**ev.result_metrics(prep, test, val), "C": C}
    coef = np.abs(model[-1].coef_).mean(axis=0)
    return ev.ExperimentResult(metrics=metrics, classes=prep.classes,
                               perf_predictions=test.perf_predictions,
                               confusion=test.confusion,
                               feature_importance=pd.Series(coef, index=feature_names),
                               model=model)
