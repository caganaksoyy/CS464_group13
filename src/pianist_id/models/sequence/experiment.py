"""One sequence model on the frozen splits: learning-rate choice on validation, then
every seed, then test once (notebook 03).

Layout: ``<out_dir>/<model name>/N<n>_<kind>/lr<lr>_seed<seed>/`` (see
:mod:`pianist_id.models.sequence.train`) plus ``selection.json`` per model and split.
The learning rate is picked from ``lr_grid`` by validation performance macro-F1 of the
first seed; the other seeds reuse it. Test metrics exist only for the picked runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch

from pianist_id import evaluation as ev
from pianist_id.models.sequence.data import Inputs
from pianist_id.pipeline import collect_sequence_runs as collect_runs
from pianist_id.models.sequence.train import (RunSpec, TrainSettings, datasets, evaluate_test,
                                              pick_device, train_run)
from pianist_id.utils.logging import read_json, write_json

__all__ = ["pick_device", "run_model", "collect_runs"]


def make_spec(model_cfg: dict[str, Any], common: dict[str, Any], lr: float, seed: int,
              length_s: float, classes: list[str]) -> RunSpec:
    train = TrainSettings(batch_size=common["batch_size"], max_epochs=common["max_epochs"],
                          patience=common["patience"], lr=float(lr),
                          weight_decay=common["weight_decay"],
                          warmup_steps=common["warmup_steps"], grad_clip=common["grad_clip"],
                          num_workers=common["num_workers"], amp=common["amp"])
    settings = {k: v for k, v in model_cfg.items() if k not in ("arch", "lr_grid", "inputs")}
    return RunSpec(arch=model_cfg["arch"], model=settings, train=train,
                   inputs=Inputs(**model_cfg.get("inputs", {})), seed=seed, length_s=length_s,
                   max_notes=common["max_notes"], classes=classes)


def run_model(name: str, model_cfg: dict[str, Any], common: dict[str, Any], cache,
              segments: pd.DataFrame, load_split: Callable[[int, str, int], pd.DataFrame],
              n: int, kind: str, seeds: list[int], hops: tuple[float, float], length_s: float,
              out_dir: Path, device: torch.device,
              extra_info: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Train, select and test one model on one (N, split kind); returns metric rows."""
    base = out_dir / name / f"N{n}_{kind}"
    preps = {s: ev.prepare(segments, load_split(n, kind, s), *hops) for s in seeds}

    def run_dir(lr: float, seed: int) -> Path:
        return base / f"lr{lr:g}_seed{seed}"

    cached: dict[int, dict] = {}

    def data_for(seed: int, spec: RunSpec) -> dict:
        if seed not in cached:
            cached.clear()
            cached[seed] = datasets(spec, cache, preps[seed])
        return cached[seed]

    first = seeds[0]
    val_scores = {}
    for lr in model_cfg["lr_grid"]:
        spec = make_spec(model_cfg, common, lr, first, length_s, preps[first].classes)
        m = train_run(run_dir(lr, first), spec, data_for(first, spec), preps[first], device,
                      extra_info)
        val_scores[float(lr)] = m["val_perf_macro_f1"]
    best_lr = max(val_scores, key=lambda lr: (val_scores[lr], -list(val_scores).index(lr)))
    write_json({"selected_on_seed": first, "val_perf_macro_f1": val_scores, "lr": best_lr},
               base / "selection.json")
    print(f"{name} N={n} {kind}: lr={best_lr:g} chosen on val (seed {first}): {val_scores}")

    rows = []
    for seed in seeds:
        spec = make_spec(model_cfg, common, best_lr, seed, length_s, preps[seed].classes)
        rd = run_dir(best_lr, seed)
        train_run(rd, spec, data_for(seed, spec), preps[seed], device, extra_info)
        if (rd / "test_metrics.json").exists():
            metrics = read_json(rd / "test_metrics.json")
        else:
            metrics = evaluate_test(rd, spec, data_for(seed, spec), preps[seed], device).metrics
        rows.append({"model": name, "N": n, "split": kind, "seed": seed, "lr": best_lr,
                     **metrics})
        print(f"{name} N={n} {kind} seed={seed}: perf_acc={metrics['perf_acc']:.3f} "
              f"perf_F1={metrics['perf_macro_f1']:.3f} seg_acc={metrics['seg_acc']:.3f}")
    return rows

