"""Sequence-model data path, piano rolls, training/resume (notebook 03 internals).

Not collected directly (no ``test_`` prefix): ``test_sequence_models.py`` runs this file
in its own interpreter, because torch and xgboost load two different OpenMP runtimes on
macOS and crash or hang when both are used in one process (D-025).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pianist_id import evaluation as ev
from pianist_id.data import metadata as md
from pianist_id.data import raw
from pianist_id.data import splits as sp
from pianist_id.data.midi_io import Performance
from pianist_id.data.note_cache import NoteCache
from pianist_id.data.segments import segment_performance
from pianist_id.features.handcrafted import build_feature_table
from pianist_id.models.sequence.data import Inputs, SegmentDataset, collate
from pianist_id.models.sequence.experiment import make_spec
from pianist_id.models.sequence.nets import piano_roll
from pianist_id.models.sequence.train import datasets, evaluate_test, train_run
from pianist_id.utils.config import load_data_config, load_raw_config


def _cache(perfs: dict[str, Performance]) -> NoteCache:
    return NoteCache.build({p: p for p in perfs}, loader=perfs.__getitem__, progress_every=0)


def _toy_perf() -> Performance:
    notes = np.array([[0.1, 0.3, 60, 100], [0.5, 2.5, 64, 50], [1.2, 1.4, 67, 127],
                      [2.2, 2.6, 72, 80]], dtype=np.float32)
    pedals = {64: np.array([[0.4, 127], [1.0, 0], [2.0, 90], [3.5, 0]], dtype=np.float32)}
    return Performance(notes=notes, pedals=pedals, duration_s=4.0)


def test_dataset_slices_like_segments_and_pedal_state() -> None:
    perf = _toy_perf()
    cache = _cache({"p1": perf})
    seg_rows = pd.DataFrame({"perf_id": ["p1", "p1"], "start_s": [0.0, 1.0], "y": [0, 0]})
    ds = SegmentDataset(cache, seg_rows, length_s=2.0, max_notes=10, inputs=Inputs(),
                        frames_per_s=10)
    expected = {s.start_s: s.notes for s in segment_performance(perf, 2.0, 1.0, min_notes=1)}
    for i, start in enumerate([0.0, 1.0]):
        item = ds[i]
        assert len(item["pitch"]) == len(expected[start])
        assert np.allclose(item["on_s"].numpy(), expected[start][:, 0])
        assert (item["pitch"].numpy() == expected[start][:, 2] - 21).all()
    first = ds[0]
    assert first["x"][:, 4].tolist() == [0.0, 1.0, 0.0]            # sustain at each onset
    assert first["pedal_frames"][0, 3].item() == 0.0 and first["pedal_frames"][0, 5].item() == 1.0
    second = ds[1]
    assert second["x"][:, 4].tolist() == [0.0, 1.0]                # 1.2 s up, 2.2 s down again
    off = SegmentDataset(cache, seg_rows, 2.0, 10, Inputs(velocity=False, pedal=False), 10)[0]
    assert (off["x"][:, 3] == 0.5).all() and (off["x"][:, 4:] == 0).all()
    assert (off["pedal_frames"] == 0).all()
    capped = SegmentDataset(cache, seg_rows, 2.0, 2, Inputs())[0]
    assert len(capped["pitch"]) == 2


def test_piano_roll_draws_onsets_durations_and_pedal() -> None:
    perf = _toy_perf()
    seg_rows = pd.DataFrame({"perf_id": ["p1"], "start_s": [0.0], "y": [0]})
    ds = SegmentDataset(_cache({"p1": perf}), seg_rows, 2.0, 10, Inputs(), frames_per_s=10)
    roll = piano_roll(collate([ds[0]]), 2.0, 10)
    assert roll.shape == (1, 4, 88, 20)
    onset, sounding = roll[0, 0], roll[0, 1]
    assert onset[60 - 21, 1].item() == pytest.approx(100 / 127)
    assert sounding[60 - 21, 1:3].tolist() == pytest.approx([100 / 127] * 2)
    assert sounding[60 - 21, 3].item() == 0.0
    assert sounding[64 - 21, 5:].min().item() == pytest.approx(50 / 127)   # runs past the end
    assert onset.sum().item() == pytest.approx((100 + 50 + 127) / 127)
    assert roll[0, 2, 0, :].tolist() == roll[0, 2, 87, :].tolist()       # pedal over pitch


@pytest.fixture
def tiny_setup(dataset_dir: Path):
    cfg = load_data_config()
    cols = cfg.columns
    meta = md.filter_quality(md.add_derived_columns(
        md.load_metadata(raw.find_files(dataset_dir, cfg.metadata_file)[0], cols), cols), cfg)
    index = raw.index_midi_files(dataset_dir)
    cache = NoteCache.build({p: index[p] for p in meta[cols.perf_id]}, progress_every=0)
    seg = cfg.segments
    table = build_feature_table({p: p for p in meta[cols.perf_id]}, seg.length_s, seg.hop_train_s,
                                seg.min_notes, progress_every=0, version=2, loader=cache.get)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        split_df = sp.random_split(meta, perf_col=cols.perf_id, label_col=cols.pianist,
                                   group_col="work_key", fractions=cfg.splits.fractions, seed=0)
    prep = ev.prepare(table[["perf_id", "seg_idx", "start_s"]], split_df, seg.hop_train_s,
                      seg.hop_eval_s)
    return cfg, cache, prep, table


def test_cache_features_equal_midi_features(tiny_setup, dataset_dir: Path) -> None:
    cfg, cache, prep, table = tiny_setup
    index = raw.index_midi_files(dataset_dir)
    seg = cfg.segments
    ids = list(table["perf_id"].unique()[:5])
    direct = build_feature_table({p: index[p] for p in ids}, seg.length_s, seg.hop_train_s,
                                 seg.min_notes, progress_every=0, version=2)
    pd.testing.assert_frame_equal(direct, table[table["perf_id"].isin(ids)].reset_index(drop=True))


def _spec(prep, arch: str, seed: int = 0, epochs: int = 6):
    seq = load_raw_config("sequence")
    common = {**seq["common"], "max_epochs": epochs, "patience": epochs}
    return make_spec(seq["models"][arch], common, 3e-3, seed, load_data_config().segments.length_s,
                     prep.classes)


def test_transformer_learns_synthetic_styles_and_is_deterministic(tiny_setup, tmp_path: Path) -> None:
    cfg, cache, prep, _ = tiny_setup
    spec = _spec(prep, "transformer")
    data = datasets(spec, cache, prep)
    dev = torch.device("cpu")
    m1 = train_run(tmp_path / "a", spec, data, prep, dev)
    m2 = train_run(tmp_path / "b", spec, data, prep, dev)
    assert m1 == {**m2, "train_seconds": m1["train_seconds"]}
    res = evaluate_test(tmp_path / "a", spec, data, prep, dev)
    assert res.metrics["perf_acc"] > res.metrics["chance"]
    # finished runs are not retrained; a changed config is refused
    assert train_run(tmp_path / "a", spec, data, prep, dev) == m1
    with pytest.raises(RuntimeError):
        train_run(tmp_path / "a", _spec(prep, "transformer", epochs=7), data, prep, dev)


def test_resume_after_interruption_matches_uninterrupted(tiny_setup, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, cache, prep, _ = tiny_setup
    spec = _spec(prep, "cnn", epochs=3)
    data = datasets(spec, cache, prep)
    dev = torch.device("cpu")
    full = train_run(tmp_path / "full", spec, data, prep, dev)

    import pianist_id.models.sequence.train as tr
    calls = {"n": 0}
    real = tr.predict_proba

    def crash_after_two_epochs(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(tr, "predict_proba", crash_after_two_epochs)
    with pytest.raises(KeyboardInterrupt):
        train_run(tmp_path / "cut", spec, data, prep, dev)
    monkeypatch.setattr(tr, "predict_proba", real)
    assert len(pd.read_csv(tmp_path / "cut" / "history.csv")) == 2
    resumed = train_run(tmp_path / "cut", spec, data, prep, dev)
    assert resumed["epochs_run"] == full["epochs_run"] == 3
    h_full = pd.read_csv(tmp_path / "full" / "history.csv")
    h_cut = pd.read_csv(tmp_path / "cut" / "history.csv")
    assert np.allclose(h_full["train_loss"].iloc[:2], h_cut["train_loss"].iloc[:2])
