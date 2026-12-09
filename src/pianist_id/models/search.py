"""Random hyperparameter search for XGBoost, scored on validation only.

Each trial samples one parameter set (trial 0 is the unchanged base configuration),
trains one model per split seed with early stopping on val, and records the val
metrics. Test data is never evaluated here. Every (trial, seed) row is appended to a
CSV as soon as it finishes, so an interrupted search resumes where it stopped; a
trial's parameters depend only on ``(search_seed, trial)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pianist_id import evaluation as ev
from pianist_id.models.xgb import fit_and_score_val
from pianist_id.utils.config import load_yaml, save_yaml
from pianist_id.utils.logging import CSVLogger


def sample_params(space: dict[str, dict[str, list]], rng: np.random.Generator) -> dict[str, Any]:
    """One draw from ``space``: ``{name: {choice|uniform|loguniform|int: [...]}}``."""
    out: dict[str, Any] = {}
    for name, spec in space.items():
        (kind, values), = spec.items()
        if kind == "choice":
            out[name] = values[int(rng.integers(len(values)))]
            out[name] = out[name].item() if hasattr(out[name], "item") else out[name]
        elif kind == "uniform":
            out[name] = float(rng.uniform(*values))
        elif kind == "loguniform":
            out[name] = float(np.exp(rng.uniform(np.log(values[0]), np.log(values[1]))))
        elif kind == "int":
            out[name] = int(rng.integers(values[0], values[1] + 1))
        else:
            raise ValueError(f"Unknown distribution {kind!r} for {name}")
    return out


def trial_params(trial: int, space: dict, base_params: dict[str, Any],
                 search_seed: int) -> dict[str, Any]:
    if trial == 0:
        return {name: base_params[name] for name in space}
    return sample_params(space, np.random.default_rng([search_seed, trial]))


def run_search(preps: dict[int, ev.Prepared], feature_names: list[str],
               base_params: dict[str, Any], space: dict, n_trials: int, search_seed: int,
               log_path: Path, fingerprint: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run (or resume) the search; returns one row per (trial, seed).

    ``fingerprint`` (e.g. the split manifest hash) is stored with the space and base
    parameters next to the log; resuming with anything different raises instead of
    mixing two searches in one log.
    """
    setup = {"base_params": base_params, "space": space, "search_seed": search_seed,
             "seeds": sorted(preps), **(fingerprint or {})}
    setup_path = log_path.with_name("search_setup.yaml")
    if setup_path.exists():
        if load_yaml(setup_path) != setup:
            raise RuntimeError(f"{setup_path} differs from this search's setup; use a new "
                               "folder or delete the old search on purpose")
    else:
        save_yaml(setup, setup_path)
    done: set[tuple[int, int]] = set()
    if log_path.exists() and log_path.stat().st_size > 0:
        prev = pd.read_csv(log_path)
        done = set(zip(prev["trial"], prev["seed"]))
    logger = CSVLogger(log_path)
    for trial in range(n_trials):
        params = trial_params(trial, space, base_params, search_seed)
        for seed, prep in preps.items():
            if (trial, seed) in done:
                continue
            _, metrics = fit_and_score_val(prep, feature_names, {**base_params, **params}, seed)
            logger.log({"trial": trial, "seed": seed,
                        **{f"param_{k}": v for k, v in params.items()}, **metrics})
        print(f"trial {trial + 1}/{n_trials} done")
    return pd.read_csv(log_path)


def summarize_trials(trials: pd.DataFrame, objective: str) -> pd.DataFrame:
    """Mean and std of the objective per trial over seeds, best first."""
    params = [c for c in trials.columns if c.startswith("param_")]
    g = trials.groupby("trial")
    out = g[params].first()
    out[f"{objective}_mean"] = g[objective].mean()
    out[f"{objective}_std"] = g[objective].std()
    out["val_perf_acc_mean"] = g["val_perf_acc"].mean()
    out["best_iteration_mean"] = g["best_iteration"].mean()
    out["n_seeds"] = g.size()
    return out.sort_values([f"{objective}_mean", "val_perf_acc_mean"], ascending=False)


def best_trial(trials: pd.DataFrame, objective: str, n_seeds: int) -> int:
    """Trial with the best mean objective among trials finished on every seed.

    Its parameters are :func:`trial_params` of this id (exact types, unlike the CSV).
    """
    summary = summarize_trials(trials, objective)
    return int(summary[summary["n_seeds"] == n_seeds].index[0])
