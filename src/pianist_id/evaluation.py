"""Model-independent evaluation shared by every model (XGBoost, LogReg, PyTorch).

A model only has to produce class probabilities for segments. :func:`prepare` joins the
segment table with a split and keeps, for val and test, only the segments on the
evaluation grid; :func:`evaluate` turns segment probabilities into segment- and
performance-level metrics. A performance's prediction is the class with the highest mean
log-probability over its evaluation segments, the same rule for every model.

``majority_rate`` is the accuracy of always predicting the most frequent training
pianist (the majority-class baseline); it is stored next to every result because the
classes are imbalanced (Ashkenazy is about 38 % of the N=5 test set).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from pianist_id.data.segments import on_eval_grid

PART_NAMES = ("train", "val", "test")


@dataclass
class Prepared:
    table: pd.DataFrame                 # every segment of the split's performances, with y
    classes: list[str]
    parts: dict[str, pd.DataFrame]      # train (all hops), val and test (evaluation grid)

    def X(self, part: str, feature_names: list[str]) -> np.ndarray:
        return self.parts[part][feature_names].to_numpy(np.float32)

    def y(self, part: str) -> np.ndarray:
        return self.parts[part]["y"].to_numpy()

    @property
    def majority_class(self) -> int:
        """Most frequent pianist among training *performances* (not segments)."""
        per_perf = self.parts["train"].groupby("perf_id")["y"].first().to_numpy()
        return int(np.bincount(per_perf, minlength=len(self.classes)).argmax())


def prepare(segments: pd.DataFrame, split_df: pd.DataFrame, hop_train_s: float,
            hop_eval_s: float) -> Prepared:
    """Attach pianist, split and integer label to every segment of ``segments``."""
    table = segments.merge(split_df[["perf_id", "pianist", "split"]], on="perf_id",
                           how="inner")
    classes = sorted(split_df["pianist"].unique())
    label = {c: i for i, c in enumerate(classes)}
    table["y"] = table["pianist"].map(label)
    eval_grid = on_eval_grid(table["start_s"].to_numpy(), hop_eval_s, hop_train_s)
    parts = {
        "train": table[table["split"] == "train"],
        "val": table[(table["split"] == "val") & eval_grid],
        "test": table[(table["split"] == "test") & eval_grid],
    }
    return Prepared(table=table, classes=classes, parts=parts)


def aggregate_by_performance(proba: np.ndarray, perf_ids: np.ndarray) -> pd.DataFrame:
    """Mean log-probability per performance; rows indexed by perf_id."""
    logp = pd.DataFrame(np.log(np.clip(proba, 1e-9, 1.0)))
    logp["perf_id"] = perf_ids
    return logp.groupby("perf_id").mean()


@dataclass
class Evaluation:
    metrics: dict[str, float]
    perf_predictions: pd.DataFrame      # perf_id, true, pred, mean log-prob per class
    confusion: pd.DataFrame             # performance level, rows = true


def evaluate(proba: np.ndarray, part: pd.DataFrame, classes: list[str],
             majority_class: int | None = None) -> Evaluation:
    """Segment and performance metrics for one part (val or test)."""
    perf = aggregate_by_performance(proba, part["perf_id"].to_numpy())
    perf.columns = classes
    truth = part.groupby("perf_id")["y"].first().loc[perf.index].to_numpy()
    pred = perf.to_numpy().argmax(axis=1)
    seg_true = part["y"].to_numpy()
    seg_pred = proba.argmax(axis=1)
    metrics = {
        "seg_acc": float(accuracy_score(seg_true, seg_pred)),
        "seg_macro_f1": float(f1_score(seg_true, seg_pred, average="macro")),
        "perf_acc": float(accuracy_score(truth, pred)),
        "perf_macro_f1": float(f1_score(truth, pred, average="macro")),
        "chance": 1.0 / len(classes),
    }
    if majority_class is not None:
        metrics["majority_rate"] = float(np.mean(truth == majority_class))
    perf_predictions = perf.reset_index()
    perf_predictions.insert(1, "true", [classes[i] for i in truth])
    perf_predictions.insert(2, "pred", [classes[i] for i in pred])
    confusion = pd.DataFrame(confusion_matrix(truth, pred, labels=range(len(classes))),
                             index=classes, columns=classes)
    return Evaluation(metrics=metrics, perf_predictions=perf_predictions, confusion=confusion)


@dataclass
class ExperimentResult:
    """One trained model evaluated on test (any model type)."""

    metrics: dict[str, float]
    classes: list[str]
    perf_predictions: pd.DataFrame            # perf_id, true, pred, one column per class
    confusion: pd.DataFrame                   # performance level, rows = true
    feature_importance: pd.Series | None = None
    model: Any = field(default=None, repr=False)


def result_metrics(prep: Prepared, test: Evaluation, val: Evaluation) -> dict[str, float]:
    """The metric row stored for every run: test metrics, sizes, then ``val_*``."""
    return {
        **{k: test.metrics[k] for k in ("seg_acc", "seg_macro_f1", "perf_acc",
                                        "perf_macro_f1", "chance", "majority_rate")},
        **{f"n_seg_{k}": int(len(v)) for k, v in prep.parts.items()},
        "n_perf_test": int(len(test.perf_predictions)),
        **{f"val_{k}": v for k, v in val.metrics.items() if k != "chance"},
    }


def majority_proba(n_rows: int, n_classes: int, majority_class: int) -> np.ndarray:
    """Probabilities of the majority-class baseline (all mass on one class)."""
    proba = np.zeros((n_rows, n_classes))
    proba[:, majority_class] = 1.0
    return proba


def per_class_f1(perf_predictions: pd.DataFrame, classes: list[str]) -> pd.Series:
    scores = f1_score(perf_predictions["true"], perf_predictions["pred"], labels=classes,
                      average=None)
    return pd.Series(scores, index=classes)


def summarize_runs(rows: pd.DataFrame, by: list[str],
                   metrics: tuple[str, ...] = ("perf_acc", "perf_macro_f1", "seg_acc")) -> pd.DataFrame:
    """'mean ± std' over seeds for each combination of ``by`` columns."""
    g = rows.groupby(by)[list(metrics)]
    mean, std = g.mean(), g.std()
    return pd.DataFrame({m: [f"{a:.3f} ± {b:.3f}" for a, b in zip(mean[m], std[m])]
                         for m in metrics}, index=mean.index)
