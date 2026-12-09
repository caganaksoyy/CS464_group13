"""Interpretation and confound analyses on finished runs (notebook 05).

Everything here reads test predictions or trained models and never feeds back into model
choice (D-029): the models, their hyperparameters and the feature sets are fixed before
any of these numbers exist.

* :func:`accuracy_by` -- performance accuracy per category (album shared with training
  or not, album-date decade, pianist) with Wilson intervals;
* :func:`recording_sensitivity` -- re-released copies of one recording as a natural
  experiment: how much of each feature's spread between performances also appears
  between two transcriptions of the *same* performance;
* :func:`grouped_permutation_importance` and :func:`shap_group_importance` -- which
  feature groups the trained XGBoost models rely on, on the test set.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import accuracy_score, f1_score

from pianist_id import evaluation as ev


def wilson_ci(k: np.ndarray | int, n: np.ndarray | int, level: float = 0.95) -> tuple:
    """Wilson score interval for k successes out of n."""
    z = norm.ppf(0.5 + level / 2)
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def accuracy_by(predictions: pd.DataFrame, column: str) -> pd.DataFrame:
    """Accuracy of ``predictions`` (columns ``true``, ``pred``, ``column``) per value."""
    correct = (predictions["true"] == predictions["pred"]).astype(int)
    g = correct.groupby(predictions[column])
    out = pd.DataFrame({"n": g.size(), "correct": g.sum()})
    out["acc"] = out["correct"] / out["n"]
    out["ci_low"], out["ci_high"] = wilson_ci(out["correct"].to_numpy(), out["n"].to_numpy())
    return out


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000,
                   seed: int = 0) -> tuple[float, float, float]:
    """Mean(a) - mean(b) with a percentile bootstrap 95 % interval."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return float(a.mean() - b.mean()), *map(float, np.percentile(diffs, [2.5, 97.5]))


def decade(year: pd.Series) -> pd.Series:
    return (year // 10 * 10).astype("Int64").astype(str) + "s"


# ---- re-release pairs ---------------------------------------------------------------------

def recording_sensitivity(perf_features: pd.DataFrame, pairs: pd.DataFrame,
                          feature_groups: dict[str, str]) -> pd.DataFrame:
    """Per feature: share of the between-performance variance that also appears between
    two copies of one recording.

    ``perf_features``: one row per performance (index ``perf_id``), feature means.
    ``pairs``: ``perf_a``, ``perf_b`` of verified re-releases. For a feature x the ratio
    is ``mean((x_a - x_b)^2) / 2`` over pairs divided by the variance of x over all
    performances: 0 means two copies always agree (the feature describes the
    performance), 1 means copies differ as much as random performances (the feature
    describes the recording or transcription).
    """
    a = perf_features.loc[pairs["perf_a"]].to_numpy(float)
    b = perf_features.loc[pairs["perf_b"]].to_numpy(float)
    within = np.nanmean((a - b) ** 2, axis=0) / 2
    total = np.nanvar(perf_features.to_numpy(float), axis=0)
    out = pd.DataFrame({"within_pair_var": within, "total_var": total,
                        "n_pairs": np.sum(np.isfinite(a - b), axis=0)},
                       index=perf_features.columns)
    out["ratio"] = out["within_pair_var"] / out["total_var"]
    out["group"] = out.index.map(feature_groups)
    return out


# ---- importance on the test set -------------------------------------------------------------

def _perf_scores(proba: np.ndarray, part: pd.DataFrame, classes: list[str]) -> dict[str, float]:
    e = ev.evaluate(proba, part, classes)
    return {"perf_macro_f1": e.metrics["perf_macro_f1"], "perf_acc": e.metrics["perf_acc"]}


def grouped_permutation_importance(model: Any, prep: ev.Prepared, feature_names: list[str],
                                   groups: dict[str, str], n_repeats: int = 10,
                                   seed: int = 0) -> pd.DataFrame:
    """Drop in test performance macro-F1 and accuracy when a whole feature group is
    shuffled across test segments (the same row permutation for every column of the
    group, so correlations inside the group are kept)."""
    part = prep.parts["test"]
    X = prep.X("test", feature_names)
    base = _perf_scores(model.predict_proba(X), part, prep.classes)
    rng = np.random.default_rng(seed)
    rows = []
    for group in sorted(set(groups[f] for f in feature_names)):
        idx = [i for i, f in enumerate(feature_names) if groups[f] == group]
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
            s = _perf_scores(model.predict_proba(Xp), part, prep.classes)
            rows.append({"group": group, "repeat": r,
                         **{f"drop_{k}": base[k] - v for k, v in s.items()}})
    return pd.DataFrame(rows)


def shap_group_importance(model: Any, X: np.ndarray, feature_names: list[str],
                          groups: dict[str, str], classes: list[str]) -> pd.DataFrame:
    """Mean |SHAP value| per feature group and class (TreeExplainer, raw margin)."""
    import shap

    values = shap.TreeExplainer(model).shap_values(X)      # [n, features, classes]
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[0] == len(classes) and values.shape[1] == len(X):
        values = values.transpose(1, 2, 0)
    per_feature = pd.DataFrame(np.abs(values).mean(axis=0), index=feature_names, columns=classes)
    return per_feature.groupby(per_feature.index.map(groups)).sum()


def per_class_report(predictions: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Precision-free summary per pianist: support, recall (accuracy) and F1."""
    f1 = f1_score(predictions["true"], predictions["pred"], labels=classes, average=None)
    rec = [accuracy_score(predictions.loc[predictions["true"] == c, "true"],
                          predictions.loc[predictions["true"] == c, "pred"])
           if (predictions["true"] == c).any() else np.nan for c in classes]
    support = [int((predictions["true"] == c).sum()) for c in classes]
    return pd.DataFrame({"support": support, "recall": rec, "f1": f1}, index=classes)


# ---- report tables ------------------------------------------------------------------------

REPORT_METRICS = ("perf_acc", "perf_macro_f1", "seg_acc", "majority_rate", "chance")


def final_table(runs: pd.DataFrame, order: list[str] | None = None) -> pd.DataFrame:
    """'mean ± std' over seeds per (N, split, model) for the report metrics."""
    g = runs.groupby(["N", "split", "model"])
    mean, std = g[list(REPORT_METRICS)].mean(), g[list(REPORT_METRICS)].std()
    out = pd.DataFrame({m: [f"{a:.3f} ± {b:.3f}" for a, b in zip(mean[m], std[m])]
                        for m in REPORT_METRICS}, index=mean.index)
    out["chance"] = [f"{c:.3f}" for c in mean["chance"]]
    out["seeds"] = g.size()
    if order:
        rank = {m: i for i, m in enumerate(order)}
        out = out.sort_index(key=lambda idx: idx.map(rank) if idx.name == "model" else idx)
    return out


def to_markdown(df: pd.DataFrame) -> str:
    """A GitHub-flavoured Markdown table (no extra dependency)."""
    flat = df.reset_index()
    header = "| " + " | ".join(map(str, flat.columns)) + " |"
    rule = "|" + "|".join("---" for _ in flat.columns) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in flat.itertuples(index=False)]
    return "\n".join([header, rule, *rows]) + "\n"
