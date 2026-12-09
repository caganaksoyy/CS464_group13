"""Segments as tensors for the PyTorch models.

The dataset is built from the same segment table as the handcrafted features
(``perf_id, start_s`` from :func:`pianist_id.pipeline.load_segment_index`, joined with a
split by :func:`pianist_id.evaluation.prepare`), so every model sees identical windows,
train hop and evaluation grid. Notes are read from the note cache.

Per note (times relative to the window start):

* ``x`` -- onset / window length, log duration, log inter-onset interval to the previous
  note, velocity / 127, sustain and soft pedal state at the onset (0/1);
* ``pitch`` -- 0..87 (A0..C8), 88 = padding.

Input ablations (D-027) replace a feature by a constant: ``velocity: false`` sets the
velocity column to 0.5 (and makes piano rolls binary), ``pedal: false`` zeroes the pedal
columns and the pedal channels. A constant carries no information, so this equals
removing the input without changing the network shape.

The piano-roll CNN additionally gets the pedal state per frame (``pedal_frames``,
[2, frames]); the roll itself is drawn on the GPU from the note tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pianist_id.data.note_cache import NoteCache

PEDAL_CCS = (64, 67)
N_PITCH = 88
PITCH_PAD = N_PITCH
NOTE_FEATURES = ["onset_frac", "log_dur", "log_ioi", "velocity", "sustain", "soft"]


@dataclass
class Inputs:
    velocity: bool = True
    pedal: bool = True


def _pedal_state(events: np.ndarray | None, times: np.ndarray) -> np.ndarray:
    """1.0 where the pedal is down at ``times`` (last event at or before t has value > 0)."""
    if events is None or not len(events):
        return np.zeros(len(times), np.float32)
    idx = np.searchsorted(events[:, 0], times, side="right") - 1
    down = np.zeros(len(times), np.float32)
    ok = idx >= 0
    down[ok] = (events[idx[ok], 1] > 0).astype(np.float32)
    return down


class SegmentDataset(Dataset):
    """One item per row of ``segments`` (columns ``perf_id``, ``start_s``, ``y``)."""

    def __init__(self, cache: NoteCache, segments: pd.DataFrame, length_s: float,
                 max_notes: int, inputs: Inputs, frames_per_s: float | None = None) -> None:
        self.length_s, self.max_notes, self.inputs = length_s, max_notes, inputs
        self.frames_per_s = frames_per_s
        self.y = segments["y"].to_numpy(np.int64)
        self.start = segments["start_s"].to_numpy(np.float64)
        perf_ids = segments["perf_id"].to_numpy()
        self.perfs = sorted(set(perf_ids))
        self.perf_idx = pd.Index(self.perfs).get_indexer(perf_ids)
        # one note table for the performances used: absolute onset, offset, pitch, velocity
        # and pedal state at the onset; segments are slices of it
        notes, pedals, offsets = [], [], [0]
        for p in self.perfs:
            perf = cache.get(p)
            n = perf.notes
            states = [_pedal_state(perf.pedals.get(cc), n[:, 0]) for cc in PEDAL_CCS]
            notes.append(np.column_stack([n, *states]).astype(np.float32))
            pedals.append({cc: perf.pedals.get(cc) for cc in PEDAL_CCS})
            offsets.append(offsets[-1] + len(n))
        self.notes = np.concatenate(notes) if notes else np.zeros((0, 6), np.float32)
        self.pedals = pedals
        self.offsets = np.asarray(offsets, dtype=np.int64)
        lo = np.empty(len(self.y), np.int64)
        hi = np.empty(len(self.y), np.int64)
        for k in range(len(self.perfs)):
            rows = np.flatnonzero(self.perf_idx == k)
            onsets = self.notes[self.offsets[k]:self.offsets[k + 1], 0]
            lo[rows] = self.offsets[k] + np.searchsorted(onsets, self.start[rows], side="left")
            hi[rows] = self.offsets[k] + np.searchsorted(onsets, self.start[rows] + length_s,
                                                         side="left")
        self.lo, self.hi = lo, np.minimum(hi, lo + max_notes)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        n = self.notes[self.lo[i]:self.hi[i]]
        start = self.start[i]
        onset = n[:, 0] - start
        dur = np.clip(n[:, 1] - n[:, 0], 1e-3, None)
        ioi = np.diff(onset, prepend=onset[:1])
        vel = n[:, 3] / 127.0 if self.inputs.velocity else np.full(len(n), 0.5, np.float32)
        ped = n[:, 4:6] if self.inputs.pedal else np.zeros((len(n), 2), np.float32)
        x = np.column_stack([onset / self.length_s, np.log(dur), np.log(ioi + 1e-3), vel, ped])
        item = {
            "x": torch.from_numpy(x.astype(np.float32)),
            "pitch": torch.from_numpy(np.clip(n[:, 2] - 21, 0, N_PITCH - 1).astype(np.int64)),
            "on_s": torch.from_numpy(onset.astype(np.float32)),
            "off_s": torch.from_numpy((onset + dur).astype(np.float32)),
            "vel": torch.from_numpy(vel.astype(np.float32)),
            "y": torch.tensor(self.y[i]),
        }
        if self.frames_per_s:
            n_frames = int(round(self.length_s * self.frames_per_s))
            t = start + (np.arange(n_frames) + 0.5) / self.frames_per_s
            pedals = self.pedals[self.perf_idx[i]]
            frames = np.stack([_pedal_state(pedals[cc], t) for cc in PEDAL_CCS])
            if not self.inputs.pedal:
                frames[:] = 0.0
            item["pedal_frames"] = torch.from_numpy(frames)
        return item


def collate(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad note tensors to the longest segment of the batch; ``mask`` marks real notes."""
    n_max = max(max(len(it["pitch"]) for it in items), 1)
    b = len(items)
    out = {
        "x": torch.zeros(b, n_max, len(NOTE_FEATURES)),
        "pitch": torch.full((b, n_max), PITCH_PAD, dtype=torch.long),
        "on_s": torch.zeros(b, n_max), "off_s": torch.zeros(b, n_max),
        "vel": torch.zeros(b, n_max),
        "mask": torch.zeros(b, n_max, dtype=torch.bool),
        "y": torch.stack([it["y"] for it in items]),
    }
    for i, it in enumerate(items):
        k = len(it["pitch"])
        for key in ("x", "pitch", "on_s", "off_s", "vel"):
            out[key][i, :k] = it[key]
        out["mask"][i, :k] = True
    if "pedal_frames" in items[0]:
        out["pedal_frames"] = torch.stack([it["pedal_frames"] for it in items])
    return out
