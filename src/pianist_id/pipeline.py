"""Steps shared by the protocol-v2 notebooks (02-05), so each notebook stays thin.

Storage layout (under ``PIANIST_ID_ROOT``; protocol v1 files are never touched):

* ``cache/notes.npz``                               -- parsed performances (NoteCache)
* ``features/handcrafted_<protocol>_L.._H.._M...parquet`` -- feature table, version 2
* ``splits/<protocol>/*.csv`` + ``MANIFEST.json``   -- frozen splits
* ``results/<protocol>/<experiment>/<UTC time>/``  -- one folder per notebook run
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from pianist_id import paths
from pianist_id.data import metadata as md
from pianist_id.data import protocol as pr
from pianist_id.data import raw
from pianist_id import evaluation as ev
from pianist_id.data.note_cache import NoteCache
from pianist_id.features.handcrafted import FEATURE_NAMES, INDEX_COLUMNS, build_feature_table
from pianist_id.models import baselines, xgb
from pianist_id.utils.config import DataConfig, is_tiny
from pianist_id.utils.logging import read_json, save_run_info, write_json

NOTE_CACHE_FILE = "notes.npz"


# ---- metadata and pianists ----------------------------------------------------------

def load_metadata(cfg: DataConfig, dataset_dir: Path) -> pd.DataFrame:
    """Quality-filtered metadata with the derived columns."""
    cols = cfg.columns
    meta_path = raw.find_files(dataset_dir, cfg.metadata_file)[0]
    return md.filter_quality(md.add_derived_columns(md.load_metadata(meta_path, cols), cols), cfg)


def select_pianists(meta: pd.DataFrame, cfg: DataConfig) -> dict[int, list[str]]:
    """Pianists per N, ranked by distinct work folders exactly as in protocol v1."""
    stats = md.per_pianist_stats(meta, cfg.columns)
    return {n: md.select_pianists(stats, n, cfg.selection.min_compositions,
                                  cfg.selection.group_level)
            for n in cfg.selection.n_classes}


# ---- note cache ---------------------------------------------------------------------

def load_or_build_note_cache(perf_ids: list[str], dataset_dir: Path | None = None,
                             rebuild: bool = False) -> NoteCache:
    """Read ``cache/notes.npz`` (local copy first); build it from the MIDI files if it
    is missing, lacks a requested performance, or ``rebuild`` is set."""
    for path in (paths.local_cache_dir() / NOTE_CACHE_FILE, paths.cache_dir() / NOTE_CACHE_FILE):
        if path.exists() and not rebuild:
            cache = NoteCache.load(path)
            if set(perf_ids) <= set(cache.perf_ids):
                print(f"Loaded note cache {path} ({len(cache)} performances)")
                return cache
    if dataset_dir is None:
        dataset_dir = raw.ensure_dataset()
    index = raw.index_midi_files(dataset_dir)
    print(f"Parsing {len(perf_ids)} MIDI files into the note cache ...")
    cache = NoteCache.build({p: index[p] for p in perf_ids})
    if cache.failed:
        print("Failed to parse:", cache.failed)
    target = paths.ensure_dir(paths.cache_dir()) / NOTE_CACHE_FILE
    cache.save(target)
    print(f"Saved {target}")
    return cache


# ---- protocol columns, features, splits ---------------------------------------------

def add_protocol_columns(meta: pd.DataFrame, cfg: DataConfig,
                         cache: NoteCache) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Canonical works, album keys and album groups (links verified on the notes).

    Every alias in the alias file must match a work folder of the data.
    """
    aliases = pr.load_work_aliases(cfg.protocol.work_aliases_file)
    out, links = pr.add_protocol_columns(meta, cfg.columns, aliases,
                                         cfg.protocol.recording_link_tol,
                                         notes_of=cache.notes,
                                         min_f1=cfg.protocol.recording_link_min_f1)
    if out.attrs["unmatched_aliases"]:
        raise ValueError(f"Aliases that match no work folder: {out.attrs['unmatched_aliases']}")
    return out, links


def feature_path(cfg: DataConfig) -> Path:
    seg = cfg.segments
    return (paths.features_dir() / f"handcrafted_{cfg.protocol.name}_L{seg.length_s:g}"
            f"_H{seg.hop_train_s:g}_M{seg.min_notes}.parquet")


def load_or_build_features(cfg: DataConfig, cache: NoteCache, perf_ids: list[str],
                           rebuild: bool = False) -> pd.DataFrame:
    """Version-``cfg.protocol.feature_version`` feature table for ``perf_ids`` (cached)."""
    path = feature_path(cfg)
    if path.exists() and not rebuild:
        cached = pd.read_parquet(path)
        if set(perf_ids) <= set(cached["perf_id"]) and list(cached.columns[3:]) == FEATURE_NAMES:
            print(f"Loaded feature cache {path}")
            return cached[cached["perf_id"].isin(perf_ids)].reset_index(drop=True)
    seg = cfg.segments
    print(f"Computing version-{cfg.protocol.feature_version} features for "
          f"{len(perf_ids)} performances ...")
    table = build_feature_table({p: p for p in perf_ids}, seg.length_s, seg.hop_train_s,
                                seg.min_notes, version=cfg.protocol.feature_version,
                                loader=cache.get, progress_every=0 if is_tiny() else 1000)
    paths.ensure_dir(path.parent)
    table.to_parquet(path, index=False)
    print(f"Saved {path}")
    return table


def load_segment_index(cfg: DataConfig) -> pd.DataFrame:
    """``perf_id, seg_idx, start_s`` of every segment: the table all models share."""
    return pd.read_parquet(feature_path(cfg), columns=INDEX_COLUMNS)


def splits_dir(cfg: DataConfig) -> Path:
    return paths.splits_dir() / cfg.protocol.name


def split_perfs(meta: pd.DataFrame, features: pd.DataFrame, cfg: DataConfig,
                pianists: list[str]) -> pd.DataFrame:
    """Performances of ``pianists`` that have at least one usable segment."""
    cols = cfg.columns
    return meta[meta[cols.pianist].isin(pianists)
                & meta[cols.perf_id].isin(set(features["perf_id"]))]


def freeze_protocol_splits(meta: pd.DataFrame, features: pd.DataFrame, cfg: DataConfig,
                           selected: dict[int, list[str]]) -> tuple[dict[str, Any], str]:
    """Make every (N, kind, seed) split and freeze them (or verify the frozen ones)."""
    splits = {}
    for n, pianists in selected.items():
        perfs = split_perfs(meta, features, cfg, pianists)
        for kind in cfg.protocol.split_kinds:
            for seed in cfg.splits.seeds:
                splits[pr.split_name(n, kind, seed)] = pr.make_split(
                    perfs, cfg.columns, kind, seed, cfg.splits.fractions)
    info = {"protocol": cfg.protocol.name, "feature_version": cfg.protocol.feature_version,
            "work_aliases_file": cfg.protocol.work_aliases_file,
            "pianists": {str(n): p for n, p in selected.items()},
            "fractions": cfg.splits.fractions, "seeds": cfg.splits.seeds}
    return pr.freeze_splits(splits, splits_dir(cfg), info)


def splits_manifest_sha(cfg: DataConfig) -> str:
    return pr.manifest_sha256(splits_dir(cfg))


def load_split(cfg: DataConfig, n: int, kind: str, seed: int) -> pd.DataFrame:
    """A frozen split, hash-checked against the manifest."""
    return pr.load_frozen_split(splits_dir(cfg), pr.split_name(n, kind, seed))


def draws_dir(cfg: DataConfig) -> Path:
    return paths.splits_dir() / f"{cfg.protocol.name}_draws"


def freeze_draw_splits(meta: pd.DataFrame, features: pd.DataFrame, cfg: DataConfig,
                       selected: dict[int, list[str]]) -> tuple[dict[str, Any], str]:
    """Work-disjoint splits for every seed in ``protocol.draw_seeds`` (D-030), frozen in
    their own folder so the main manifest, and every hash recorded from it, stays as is.
    Seeds that are also main splits must give the same files; raises otherwise."""
    splits = {}
    for n, pianists in selected.items():
        perfs = split_perfs(meta, features, cfg, pianists)
        for seed in cfg.protocol.draw_seeds:
            splits[pr.split_name(n, "work", seed)] = pr.make_split(
                perfs, cfg.columns, "work", seed, cfg.splits.fractions)
    info = {"protocol": cfg.protocol.name, "split_kind": "work",
            "pianists": {str(n): p for n, p in selected.items()},
            "fractions": cfg.splits.fractions, "seeds": cfg.protocol.draw_seeds}
    manifest, status = pr.freeze_splits(splits, draws_dir(cfg), info)
    main = pr.load_manifest(splits_dir(cfg))["splits"]
    differ = sorted(name for name, e in manifest["splits"].items()
                    if name in main and main[name]["sha256"] != e["sha256"])
    if differ:
        raise RuntimeError(f"Draw splits {differ} differ from the main frozen splits")
    return manifest, status


def load_draw_split(cfg: DataConfig, n: int, seed: int) -> pd.DataFrame:
    return pr.load_frozen_split(draws_dir(cfg), pr.split_name(n, "work", seed))


# ---- run folders ----------------------------------------------------------------------

def experiment_dir(cfg: DataConfig, experiment: str) -> Path:
    return paths.results_dir() / cfg.protocol.name / experiment


def new_run_dir(cfg: DataConfig, experiment: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return paths.ensure_dir(experiment_dir(cfg, experiment) / stamp)


def open_run(cfg: DataConfig, experiment: str, resume: str = "") -> Path:
    """A new timestamped run folder, or the existing folder ``resume`` to continue."""
    if not resume:
        return new_run_dir(cfg, experiment)
    path = experiment_dir(cfg, experiment) / resume
    if not path.is_dir():
        raise FileNotFoundError(f"No run folder {path} to resume")
    return path


class RunTable:
    """``runs.csv`` of a run folder, rewritten after every finished run, so a notebook
    rerun on the same folder (``resume``) skips what is already done."""

    def __init__(self, path: Path, keys: list[str]) -> None:
        self.path, self.keys = path, keys
        self.rows: list[dict[str, Any]] = (pd.read_csv(path).to_dict("records")
                                           if path.exists() else [])

    def done(self, **key: Any) -> bool:
        return any(all(str(r[k]) == str(v) for k, v in key.items()) for r in self.rows)

    def add(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        self.frame().to_csv(self.path, index=False)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def latest_run_dir(cfg: DataConfig, experiment: str, required: str | None = None) -> Path:
    """Most recent run folder of ``experiment`` (that contains ``required``, if given)."""
    base = experiment_dir(cfg, experiment)
    runs = sorted(d for d in base.iterdir() if d.is_dir()
                  and (required is None or (d / required).exists())) if base.exists() else []
    if not runs:
        raise FileNotFoundError(f"No run of {experiment!r} in {base}"
                                + (f" containing {required}" if required else ""))
    return runs[-1]


def record_run(run_dir: Path, cfg: DataConfig, config: dict[str, Any],
               extra: dict[str, Any] | None = None) -> None:
    """config.yaml + run_info.json (versions, git commit) + the split manifest and its
    SHA-256, so every result can be traced to the exact split files."""
    sdir = splits_dir(cfg)
    shutil.copy2(sdir / pr.MANIFEST, run_dir / "splits_MANIFEST.json")
    save_run_info(run_dir, config, seed=None,
                  extra={"protocol": cfg.protocol.name,
                         "splits_manifest_sha256": pr.manifest_sha256(sdir), **(extra or {})})


def save_result(run_dir: Path, tag: str, result: ev.ExperimentResult,
                save_model: bool = False) -> None:
    """Per-performance predictions, confusion matrix and feature importance of one run
    (and the XGBoost model itself if ``save_model``)."""
    out = paths.ensure_dir(run_dir / "predictions")
    result.perf_predictions.to_csv(out / f"{tag}.csv", index=False)
    result.confusion.to_csv(out / f"{tag}_confusion.csv")
    if result.feature_importance is not None:
        imp = paths.ensure_dir(run_dir / "importance")
        result.feature_importance.rename("importance").to_csv(imp / f"{tag}.csv")
    if save_model:
        result.model.save_model(paths.ensure_dir(run_dir / "models") / f"{tag}.ubj")


def run_feature_model(model: str, features: pd.DataFrame, split_df: pd.DataFrame,
                      feature_names: list[str], seed: int, cfg: DataConfig,
                      settings: dict[str, Any]) -> ev.ExperimentResult:
    """One model on the handcrafted features: ``majority``, ``logreg`` (settings =
    the logreg config) or ``xgb`` (settings = XGBoost parameters)."""
    hops = (cfg.segments.hop_train_s, cfg.segments.hop_eval_s)
    if model == "majority":
        return baselines.run_majority(features[INDEX_COLUMNS], split_df, *hops)
    if model == "logreg":
        return baselines.run_logreg(features, split_df, feature_names, settings["C_grid"],
                                    seed, *hops, max_iter=settings["max_iter"])
    if model == "xgb":
        return xgb.run_experiment(features, split_df, feature_names, settings, seed, *hops,
                                  importance_at_best=True)
    raise ValueError(f"Unknown model {model!r}")


def collect_sequence_runs(out_dir: Path) -> pd.DataFrame:
    """Every finished, selected sequence-model run under ``out_dir`` (notebook 03): one
    row per ``test_metrics.json``. Kept here so reading results never imports torch."""
    rows = []
    for path in sorted(out_dir.glob("*/N*_*/lr*_seed*/test_metrics.json")):
        model, nk, run = path.parts[-4], path.parts[-3], path.parts[-2]
        n, kind = nk[1:].split("_", 1)
        lr, seed = run[2:].split("_seed")
        rows.append({"model": model, "N": int(n), "split": kind, "seed": int(seed),
                     "lr": float(lr), "run_dir": str(path.parent), **read_json(path)})
    return pd.DataFrame(rows)


def write_summary(run_dir: Path, runs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and std over seeds of the report metrics, as CSV and JSON."""
    metrics = ["perf_acc", "perf_macro_f1", "seg_acc", "seg_macro_f1", "majority_rate", "chance"]
    metrics = [m for m in metrics if m in runs]
    agg = runs.groupby(by)[metrics].agg(["mean", "std"])
    agg.to_csv(run_dir / "summary.csv")
    write_json({" / ".join(map(str, k if isinstance(k, tuple) else (k,))): {
        m: {"mean": float(agg.loc[k, (m, "mean")]), "std": float(agg.loc[k, (m, "std")])}
        for m in metrics} for k in agg.index}, run_dir / "summary.json")
    return agg
