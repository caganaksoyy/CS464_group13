"""Evaluation protocol v2: canonical works, album groups and frozen split files.

Protocol v1 (progress report) grouped the work-disjoint split by the work folder. v2
(D-019 to D-021) adds:

* ``work_key_canonical`` -- the work folder after merging folders that hold the same
  work under two names (``configs/work_aliases.yaml``). The work split groups by it.
* ``album_key`` -- ``pianist | album``. Album titles alone collide across pianists
  ("Beethoven: Piano Sonatas"), so the pianist is part of the key.
* ``album_group`` -- albums linked through *recording links* (the same pianist plays the
  same movement, or the same canonical work stored in two folders, with durations
  within ``tol``: most likely one recording released twice) form one group, so a
  re-release cannot sit on the other side of an album-disjoint split.
  Over-linking only makes groups coarser, which keeps the split valid.

Splits are written once to ``splits/<protocol>/`` with a ``MANIFEST.json`` holding the
SHA-256 of every CSV plus counts. Every later run loads them through
:func:`load_frozen_split`, which refuses a file whose hash does not match, and
:func:`freeze_splits` refuses to overwrite frozen files with different content.
"""

from __future__ import annotations

import hashlib
import io
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from pianist_id import paths
from pianist_id.data import splits as sp
from pianist_id.data.alignment import note_match_f1
from pianist_id.utils.config import ColumnsConfig, load_yaml

MANIFEST = "MANIFEST.json"
SPLIT_KINDS = {"work": "work_key_canonical", "random": "work_key_canonical",
               "album": "album_group"}


# ---- derived columns ----------------------------------------------------------------

def _nfc(value: object) -> object:
    return unicodedata.normalize("NFC", value) if isinstance(value, str) else value


def load_work_aliases(filename: str) -> dict[str, str]:
    """``configs/<filename>`` -> {alias work folder: canonical work folder} (NFC)."""
    values = load_yaml(paths.configs_dir() / filename).get("aliases") or {}
    return {_nfc(k): _nfc(v) for k, v in values.items()}


def apply_work_aliases(df: pd.DataFrame, aliases: dict[str, str]) -> tuple[pd.Series, list[str]]:
    """Canonical work key per row, and the alias keys that match no row."""
    work = df["work_key"].map(_nfc)
    present = set(work.dropna())
    unmatched = sorted(a for a in aliases if a not in present)
    return work.replace(aliases), unmatched


def recording_links(df: pd.DataFrame, cols: ColumnsConfig, tol: float,
                    notes_of: Callable[[str], np.ndarray] | None = None) -> pd.DataFrame:
    """Candidate pairs of one recording released twice, optionally verified.

    Candidates: same pianist and canonical work, relative duration difference below
    ``tol``, and either the same movement or two different original work folders. With
    ``notes_of`` (perf_id -> notes array) each pair also gets ``match_f1`` and ``lag_s``
    from :func:`~pianist_id.data.alignment.note_match_f1`.
    """
    rows = []
    keep = ["work_key", "movement_key", cols.perf_id, cols.duration_s]
    for (pianist, _), g in df.groupby([cols.pianist, "work_key_canonical"]):
        if len(g) < 2:
            continue
        g = g[keep].sort_values(cols.duration_s)
        d = g[cols.duration_s].to_numpy(dtype=float)
        ids, mv, wk = (g[c].to_numpy() for c in (cols.perf_id, "movement_key", "work_key"))
        for i in range(len(g)):
            j = i + 1
            while j < len(g) and d[j] - d[i] < tol * max(d[j], 1e-9):
                if mv[i] == mv[j] or wk[i] != wk[j]:
                    rows.append({"pianist": pianist, "perf_a": ids[i], "perf_b": ids[j],
                                 "duration_a": d[i], "duration_b": d[j]})
                j += 1
    links = pd.DataFrame(rows, columns=["pianist", "perf_a", "perf_b", "duration_a",
                                        "duration_b"])
    if notes_of is not None:
        scores = [note_match_f1(notes_of(a), notes_of(b))
                  for a, b in zip(links["perf_a"], links["perf_b"])]
        links["match_f1"] = [s[0] for s in scores]
        links["lag_s"] = [s[1] for s in scores]
    return links


def _components(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, str]:
    """Union-find; every node is labelled with the smallest node of its component."""
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {n: find(n) for n in nodes}


def add_protocol_columns(df: pd.DataFrame, cols: ColumnsConfig, aliases: dict[str, str],
                         tol: float, notes_of: Callable[[str], np.ndarray] | None = None,
                         min_f1: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Copy of ``df`` with ``work_key_canonical``, ``album_key`` and ``album_group``,
    plus the table of all candidate recording links.

    With ``notes_of``, only candidate links whose notes align (``match_f1 >= min_f1``)
    join albums; without it every duration-based candidate does (coarser groups).
    ``out.attrs["unmatched_aliases"]`` lists alias keys that match no row.
    """
    out = df.copy()
    out["work_key_canonical"], unmatched = apply_work_aliases(out, aliases)
    out["album_key"] = out[cols.pianist].astype(str) + " | " + out[cols.album].astype(str)
    links = recording_links(out, cols, tol, notes_of)
    used = links if notes_of is None else links[links["match_f1"] >= min_f1]
    album_of = out.set_index(cols.perf_id)["album_key"]
    edges = [(album_of[a], album_of[b]) for a, b in zip(used["perf_a"], used["perf_b"])]
    label = _components(sorted(out["album_key"].unique()), edges)
    out["album_group"] = out["album_key"].map(label)
    out.attrs["unmatched_aliases"] = unmatched
    return out, links


# ---- making and freezing splits -----------------------------------------------------

def split_name(n: int, kind: str, seed: int) -> str:
    return f"N{n}_{kind}_seed{seed}"


def make_split(perfs: pd.DataFrame, cols: ColumnsConfig, kind: str, seed: int,
               fractions: list[float]) -> pd.DataFrame:
    """One split of ``perfs``: ``work`` / ``album`` group-disjoint, ``random`` stratified."""
    if kind not in SPLIT_KINDS:
        raise ValueError(f"Unknown split kind {kind!r}; known: {list(SPLIT_KINDS)}")
    splitter = {"work": sp.group_split, "random": sp.random_split,
                "album": sp.stratified_group_split}[kind]
    return splitter(perfs, perf_col=cols.perf_id, label_col=cols.pianist,
                    group_col=SPLIT_KINDS[kind], fractions=fractions, seed=seed)


def _csv_bytes(split_df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    split_df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_entry(split_df: pd.DataFrame, data: bytes) -> dict[str, object]:
    """Hash and counts of one split, as stored in the manifest."""
    per_pianist = split_df.pivot_table(index="pianist", columns="split", values="perf_id",
                                       aggfunc="count", fill_value=0)
    per_pianist = per_pianist.reindex(columns=list(sp.SPLIT_NAMES), fill_value=0)
    train = split_df[split_df["split"] == "train"]["pianist"].value_counts()
    majority = str(train.sort_index().idxmax())
    test = split_df[split_df["split"] == "test"]
    return {
        "sha256": _sha256(data),
        "attempt": int(split_df.attrs.get("attempt", 0)),
        "n_perf": {s: int((split_df["split"] == s).sum()) for s in sp.SPLIT_NAMES},
        "n_groups": {s: int(split_df.loc[split_df["split"] == s, "group"].nunique())
                     for s in sp.SPLIT_NAMES},
        "per_pianist": {p: {s: int(v) for s, v in row.items()}
                        for p, row in per_pianist.iterrows()},
        "majority_class": majority,
        "majority_rate_test": float((test["pianist"] == majority).mean()),
    }


def load_manifest(directory: Path) -> dict[str, object]:
    with open(directory / MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def manifest_sha256(directory: Path) -> str:
    return _sha256((directory / MANIFEST).read_bytes())


def freeze_splits(splits: dict[str, pd.DataFrame], directory: Path,
                  info: dict[str, object] | None = None) -> tuple[dict[str, object], str]:
    """Write ``splits`` and their manifest, or verify them against an existing manifest.

    Returns the manifest and ``"written"`` or ``"verified"``. Raises ``RuntimeError`` if
    frozen files exist and any regenerated split differs from them (nothing is
    overwritten; delete the folder on purpose to re-freeze).
    """
    data = {name: _csv_bytes(df) for name, df in splits.items()}
    if (directory / MANIFEST).exists():
        manifest = load_manifest(directory)
        frozen = manifest["splits"]
        differ = sorted(n for n in data if n not in frozen
                        or frozen[n]["sha256"] != _sha256(data[n]))
        if differ:
            raise RuntimeError(f"Frozen splits in {directory} differ from the regenerated "
                               f"ones for {differ}. Refusing to overwrite.")
        for name in data:
            load_frozen_split(directory, name)          # files on disk are intact
        return manifest, "verified"
    paths.ensure_dir(directory)
    for name, payload in data.items():
        (directory / f"{name}.csv").write_bytes(payload)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(info or {}),
        "splits": {name: manifest_entry(df, data[name]) for name, df in splits.items()},
    }
    with open(directory / MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    return manifest, "written"


def load_frozen_split(directory: Path, name: str) -> pd.DataFrame:
    """Read ``<name>.csv`` after checking its SHA-256 against the manifest."""
    manifest = load_manifest(directory)
    if name not in manifest["splits"]:
        raise KeyError(f"{name} is not in {directory / MANIFEST}")
    data = (directory / f"{name}.csv").read_bytes()
    if _sha256(data) != manifest["splits"][name]["sha256"]:
        raise RuntimeError(f"{directory / name}.csv does not match its manifest hash")
    out = pd.read_csv(io.BytesIO(data), dtype={"perf_id": str, "group": str})
    out.attrs["attempt"] = manifest["splits"][name]["attempt"]
    return out


def album_shared(split_df: pd.DataFrame, meta: pd.DataFrame, perf_col: str,
                 column: str = "album_group") -> pd.Series:
    """For each test performance: does a training performance share its album group?"""
    m = split_df.merge(meta[[perf_col, column]].rename(columns={perf_col: "perf_id"}),
                       on="perf_id", how="left")
    train_albums = set(m.loc[m["split"] == "train", column])
    test = m[m["split"] == "test"]
    return pd.Series(np.isin(test[column], list(train_albums)), index=test["perf_id"],
                     name=f"{column}_in_train")
