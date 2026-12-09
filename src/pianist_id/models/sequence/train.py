"""Training, checkpointing and evaluation of the sequence models (notebook 03).

Same protocol as XGBoost (D-026): classes weighted ``balanced`` on the training segments
(cross-entropy weights ``n / (K n_c)``), model selection and early stopping on the
validation performance macro-F1, test evaluated once with the selected checkpoint, and
performance predictions from the mean segment log-probability
(:func:`pianist_id.evaluation.evaluate`).

A run folder holds ``config.yaml``, ``run_info.json``, ``last.pt`` (everything needed to
resume after a disconnect: model, optimizer, scheduler, scaler, history, early-stopping
state), ``best.pt`` (weights of the best validation epoch), ``history.csv`` and, once
finished, ``val_metrics.json``; ``test_metrics.json`` and the test predictions are
written only by :func:`evaluate_test`. The shuffling order of epoch ``e`` depends only on
``(seed, e)``, so a resumed run sees the same batches as an uninterrupted one.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from pianist_id import evaluation as ev
from pianist_id.models.sequence.data import Inputs, SegmentDataset, collate
from pianist_id.models.sequence.nets import build_model
from pianist_id.utils.config import load_yaml, save_yaml
from pianist_id.utils.logging import read_json, save_run_info, write_json
from pianist_id.utils.seed import seed_everything


@dataclass
class TrainSettings:
    batch_size: int
    max_epochs: int
    patience: int
    lr: float
    weight_decay: float
    warmup_steps: int
    grad_clip: float
    num_workers: int
    amp: bool


def pick_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def balanced_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)


def _loader(ds: SegmentDataset, settings: TrainSettings, device: torch.device,
            shuffle_seed: int | None = None) -> DataLoader:
    gen = None
    if shuffle_seed is not None:
        gen = torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(ds, batch_size=settings.batch_size, shuffle=shuffle_seed is not None,
                      generator=gen, collate_fn=collate, num_workers=settings.num_workers,
                      pin_memory=device.type == "cuda",
                      persistent_workers=False)


def _to(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict_proba(model: nn.Module, ds: SegmentDataset, settings: TrainSettings,
                  device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for batch in _loader(ds, settings, device):
        with torch.autocast(device.type, dtype=torch.float16,
                            enabled=settings.amp and device.type == "cuda"):
            logits = model(_to(batch, device))
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def _schedule(optimizer: torch.optim.Optimizer, warmup: int, total: int):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@dataclass
class RunSpec:
    """Everything that defines one training run (stored as config.yaml)."""

    arch: str
    model: dict[str, Any]
    train: TrainSettings
    inputs: Inputs
    seed: int
    length_s: float
    max_notes: int
    classes: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {"arch": self.arch, "model": self.model, "train": vars(self.train),
                "inputs": vars(self.inputs), "seed": self.seed, "length_s": self.length_s,
                "max_notes": self.max_notes, "classes": self.classes}


def datasets(spec: RunSpec, cache, prep: ev.Prepared) -> dict[str, SegmentDataset]:
    fps = spec.model.get("frames_per_s") if spec.arch == "cnn" else None
    return {part: SegmentDataset(cache, prep.parts[part], spec.length_s, spec.max_notes,
                                 spec.inputs, fps)
            for part in ev.PART_NAMES}


def train_run(run_dir: Path, spec: RunSpec, data: dict[str, SegmentDataset],
              prep: ev.Prepared, device: torch.device,
              extra_info: dict[str, Any] | None = None) -> dict[str, float]:
    """Train (or resume, or skip if finished) one run; returns its validation metrics."""
    run_dir.mkdir(parents=True, exist_ok=True)
    config = spec.as_dict()
    if (run_dir / "config.yaml").exists():
        if load_yaml(run_dir / "config.yaml") != load_yaml_roundtrip(config, run_dir):
            raise RuntimeError(f"{run_dir} holds a run with a different config")
    else:
        save_run_info(run_dir, config, seed=spec.seed, extra=extra_info)
    if (run_dir / "val_metrics.json").exists():
        return read_json(run_dir / "val_metrics.json")

    seed_everything(spec.seed)
    k = len(spec.classes)
    model = build_model(spec.arch, k, spec.length_s, spec.max_notes, spec.model).to(device)
    ts = spec.train
    optimizer = torch.optim.AdamW(model.parameters(), lr=ts.lr, weight_decay=ts.weight_decay)
    steps_per_epoch = math.ceil(len(data["train"]) / ts.batch_size)
    scheduler = _schedule(optimizer, ts.warmup_steps, ts.max_epochs * steps_per_epoch)
    use_amp = ts.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_weights(prep.y("train"), k).to(device))
    val_weights = balanced_weights(prep.y("val"), k)
    state = {"epoch": -1, "best": (-1.0, -math.inf), "best_epoch": -1, "bad_epochs": 0,
             "history": []}
    last = run_dir / "last.pt"
    if last.exists():
        ckpt = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        state = ckpt["state"]
        print(f"  resumed {run_dir.name} after epoch {state['epoch'] + 1}")

    for epoch in range(state["epoch"] + 1, ts.max_epochs):
        if state["bad_epochs"] >= ts.patience:
            break
        t0 = time.time()
        model.train()
        total, n_seen = 0.0, 0
        for batch in _loader(data["train"], ts, device, shuffle_seed=spec.seed * 1000 + epoch):
            batch = _to(batch, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(batch).float(), batch["y"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), ts.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(batch["y"])
            n_seen += len(batch["y"])
        proba = predict_proba(model, data["val"], ts, device)
        val = ev.evaluate(proba, prep.parts["val"], prep.classes, prep.majority_class)
        y_val = torch.from_numpy(prep.y("val"))
        val_loss = float(nn.functional.nll_loss(torch.log(torch.from_numpy(proba).clamp_min(1e-9)),
                                                y_val, weight=val_weights))
        score = (val.metrics["perf_macro_f1"], -val_loss)
        improved = score > tuple(state["best"])
        if improved:
            state.update(best=score, best_epoch=epoch, bad_epochs=0)
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        state["history"].append({
            "epoch": epoch, "train_loss": total / max(n_seen, 1), "val_loss": val_loss,
            "val_perf_macro_f1": val.metrics["perf_macro_f1"],
            "val_perf_acc": val.metrics["perf_acc"], "val_seg_acc": val.metrics["seg_acc"],
            "lr": scheduler.get_last_lr()[0], "seconds": time.time() - t0, "improved": improved})
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "state": state}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
        h = state["history"][-1]
        print(f"  {run_dir.name} epoch {epoch + 1}/{ts.max_epochs} loss={h['train_loss']:.3f} "
              f"val_loss={val_loss:.3f} val_perf_F1={h['val_perf_macro_f1']:.3f} "
              f"({h['seconds']:.0f} s){' *' if improved else ''}")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    val = ev.evaluate(predict_proba(model, data["val"], ts, device), prep.parts["val"],
                      prep.classes, prep.majority_class)
    metrics = {f"val_{k}": v for k, v in val.metrics.items() if k != "chance"}
    metrics.update(best_epoch=state["best_epoch"], epochs_run=state["epoch"] + 1,
                   n_params=sum(p.numel() for p in model.parameters()),
                   train_seconds=float(sum(h["seconds"] for h in state["history"])))
    write_json(metrics, run_dir / "val_metrics.json")
    return metrics


def load_yaml_roundtrip(values: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """``values`` as it reads back from YAML (tuples become lists, etc.)."""
    tmp = run_dir / ".config_check.yaml"
    save_yaml(values, tmp)
    out = load_yaml(tmp)
    tmp.unlink()
    return out


def evaluate_test(run_dir: Path, spec: RunSpec, data: dict[str, SegmentDataset],
                  prep: ev.Prepared, device: torch.device) -> ev.ExperimentResult:
    """Test metrics of the best checkpoint (written once; read back afterwards)."""
    model = build_model(spec.arch, len(spec.classes), spec.length_s, spec.max_notes,
                        spec.model).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    test = ev.evaluate(predict_proba(model, data["test"], spec.train, device),
                       prep.parts["test"], prep.classes, prep.majority_class)
    val_metrics = read_json(run_dir / "val_metrics.json")
    metrics = {**{k: test.metrics[k] for k in ("seg_acc", "seg_macro_f1", "perf_acc",
                                               "perf_macro_f1", "chance", "majority_rate")},
               **{f"n_seg_{k}": int(len(v)) for k, v in prep.parts.items()},
               "n_perf_test": int(len(test.perf_predictions)), **val_metrics}
    write_json(metrics, run_dir / "test_metrics.json")
    test.perf_predictions.to_csv(run_dir / "test_predictions.csv", index=False)
    test.confusion.to_csv(run_dir / "test_confusion.csv")
    return ev.ExperimentResult(metrics=metrics, classes=prep.classes,
                               perf_predictions=test.perf_predictions,
                               confusion=test.confusion)
