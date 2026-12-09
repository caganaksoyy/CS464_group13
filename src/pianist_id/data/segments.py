"""Cut a parsed performance into fixed-length windows.

A :class:`Segment` holds the same arrays as :class:`~pianist_id.data.midi_io.Performance`
with times relative to the window start, so any model (handcrafted features, piano
rolls, token sequences) can be built from it. Notes belong to the window their onset
falls in; their offsets may run past the window end.

Windows are cut once with the training hop. Evaluation uses a coarser hop
(``hop_eval_s``, a multiple of ``hop_train_s``) and keeps only the windows whose start
lies on that grid (:func:`on_eval_grid`), so one segment table serves every split.

A performance shorter than one window gives a single window whose ``span_s`` (the time
it really covers) is the performance duration; full windows have ``span_s == length_s``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pianist_id.data.midi_io import Performance


@dataclass
class Segment:
    seg_idx: int
    start_s: float
    length_s: float
    notes: np.ndarray                                   # [n, 4], times relative to start_s
    pedals: dict[int, np.ndarray] = field(default_factory=dict)
    span_s: float | None = None                         # None -> length_s
    held: dict[int, bool] = field(default_factory=dict)  # pedal down at time 0 (synthetic event)

    def __post_init__(self) -> None:
        if self.span_s is None:
            self.span_s = self.length_s

    @property
    def n_notes(self) -> int:
        return int(self.notes.shape[0])


def window_starts(duration_s: float, length_s: float, hop_s: float) -> np.ndarray:
    """Starts of full-length windows; a performance shorter than one window gets one."""
    if duration_s <= length_s:
        return np.zeros(1)
    n = int(np.floor((duration_s - length_s) / hop_s + 1e-9)) + 1
    return np.arange(n) * hop_s


def _clip_pedal(events: np.ndarray, start: float, end: float) -> tuple[np.ndarray, bool]:
    """Events inside [start, end), shifted to the window. A pedal already held at
    ``start`` gets a synthetic press at time 0 so the window knows it is down; the
    second return value says whether that happened."""
    inside = events[(events[:, 0] >= start) & (events[:, 0] < end)].copy()
    inside[:, 0] -= start
    before = events[events[:, 0] < start]
    held = bool(len(before) and before[-1, 1] > 0)
    if held:
        inside = np.vstack([np.array([[0.0, before[-1, 1]]], dtype=events.dtype), inside])
    return inside, held


def segment_performance(perf: Performance, length_s: float, hop_s: float,
                        min_notes: int) -> list[Segment]:
    """Windows of ``length_s`` every ``hop_s`` seconds with at least ``min_notes`` notes."""
    onsets = perf.notes[:, 0]
    segments = []
    for i, start in enumerate(window_starts(perf.duration_s, length_s, hop_s)):
        end = start + length_s
        lo, hi = np.searchsorted(onsets, [start, end], side="left")
        if hi - lo < min_notes:
            continue
        notes = perf.notes[lo:hi].copy()
        notes[:, :2] -= start
        clipped = {cc: _clip_pedal(ev, start, end) for cc, ev in perf.pedals.items()}
        segments.append(Segment(seg_idx=i, start_s=float(start), length_s=length_s,
                                notes=notes, pedals={cc: ev for cc, (ev, _) in clipped.items()},
                                span_s=min(length_s, max(perf.duration_s - start, 1e-3)),
                                held={cc: h for cc, (_, h) in clipped.items()}))
    return segments


def on_eval_grid(start_s: np.ndarray, hop_eval_s: float, hop_train_s: float) -> np.ndarray:
    """Boolean mask: which window starts lie on the evaluation hop grid."""
    ratio = hop_eval_s / hop_train_s
    if not np.isclose(ratio, round(ratio)) or ratio < 1:
        raise ValueError(f"hop_eval_s ({hop_eval_s}) must be a multiple of hop_train_s "
                         f"({hop_train_s})")
    k = np.asarray(start_s) / hop_eval_s
    return np.isclose(k, np.round(k))
