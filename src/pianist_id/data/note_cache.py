"""All parsed performances in one ``.npz`` file.

Parsing ~5.7k MIDI files takes minutes; the cache is built once (notebook 02) and then
serves the handcrafted features, the recording-link check and the sequence models
(notebook 03), which read it from local disk on Colab. ``get`` returns the same
:class:`~pianist_id.data.midi_io.Performance` as parsing the file (same float32 arrays).

Layout: notes of every performance concatenated (``notes`` [total, 4]) with
``note_offsets`` [n_perf + 1]; the same for each pedal controller (``pedal_<cc>``,
``pedal_<cc>_offsets``); ``perf_ids`` and ``durations`` per performance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from pianist_id.data.midi_io import PEDAL_CCS, Performance, load_performance


class NoteCache:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = arrays
        self.perf_ids = [str(p) for p in arrays["perf_ids"]]
        self.index = {p: i for i, p in enumerate(self.perf_ids)}
        self.failed: dict[str, str] = {}

    def __contains__(self, perf_id: str) -> bool:
        return perf_id in self.index

    def __len__(self) -> int:
        return len(self.perf_ids)

    def notes(self, perf_id: str) -> np.ndarray:
        i = self.index[perf_id]
        off = self.arrays["note_offsets"]
        return self.arrays["notes"][off[i]:off[i + 1]]

    def get(self, perf_id: str) -> Performance:
        i = self.index[perf_id]
        pedals = {}
        for cc in PEDAL_CCS:
            off = self.arrays[f"pedal_{cc}_offsets"]
            if off[i + 1] > off[i]:
                pedals[cc] = self.arrays[f"pedal_{cc}"][off[i]:off[i + 1]]
        return Performance(notes=self.notes(perf_id), pedals=pedals,
                           duration_s=float(self.arrays["durations"][i]))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        tmp = path.with_name(path.name + ".part.npz")
        np.savez(tmp, **self.arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "NoteCache":
        with np.load(path, allow_pickle=False) as z:
            return cls({k: z[k] for k in z.files})

    @classmethod
    def build(cls, midi_files: dict[str, Path],
              loader: Callable[[Path], Performance] = load_performance,
              progress_every: int = 1000) -> "NoteCache":
        """Parse every file; unreadable ones are skipped and listed in ``.failed``."""
        perfs: list[Performance] = []
        ids: list[str] = []
        failed: dict[str, str] = {}
        for i, (perf_id, path) in enumerate(midi_files.items(), 1):
            try:
                perfs.append(loader(path))
                ids.append(perf_id)
            except Exception as e:  # noqa: BLE001 - corrupt files are reported, not fatal
                failed[perf_id] = f"{type(e).__name__}: {e}"
            if progress_every and i % progress_every == 0:
                print(f"  parsed {i}/{len(midi_files)}")

        def concat(chunks: list[np.ndarray], width: int) -> tuple[np.ndarray, np.ndarray]:
            lengths = [len(c) for c in chunks]
            offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
            data = (np.concatenate(chunks).astype(np.float32) if sum(lengths)
                    else np.zeros((0, width), np.float32))
            return data, offsets

        arrays: dict[str, np.ndarray] = {}
        arrays["notes"], arrays["note_offsets"] = concat([p.notes for p in perfs], 4)
        for cc in PEDAL_CCS:
            chunks = [p.pedals.get(cc, np.zeros((0, 2), np.float32)) for p in perfs]
            arrays[f"pedal_{cc}"], arrays[f"pedal_{cc}_offsets"] = concat(chunks, 2)
        arrays["perf_ids"] = np.asarray(ids, dtype=str)
        arrays["durations"] = np.asarray([p.duration_s for p in perfs], dtype=np.float64)
        cache = cls(arrays)
        cache.failed = failed
        return cache
