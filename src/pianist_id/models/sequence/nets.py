"""The three sequence models. Each takes a collated batch and returns class logits.

* :class:`RollCNN` -- a 2-D CNN on a piano roll drawn on the device from the notes:
  channel 0 = note onsets (velocity at the onset frame), channel 1 = sounding notes
  (velocity over the note's duration), channels 2-3 = sustain and soft pedal, repeated
  over pitch. 88 pitches x ``length_s * frames_per_s`` frames.
* :class:`NoteLSTM` -- a bidirectional LSTM over the note sequence.
* :class:`NoteTransformer` -- a Transformer encoder over the note sequence (learned
  position per note index; the onset time is one of the note features).

Both sequence models embed a note as ``Linear(note features) + Embedding(pitch)`` and
pool with a masked mean over the notes.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from pianist_id.models.sequence.data import N_PITCH, NOTE_FEATURES, PITCH_PAD


def piano_roll(batch: dict[str, torch.Tensor], length_s: float, frames_per_s: float) -> torch.Tensor:
    """[B, 4, 88, frames] roll from padded note tensors (see module doc)."""
    mask, pitch = batch["mask"], batch["pitch"]
    b, n_frames = mask.shape[0], int(round(length_s * frames_per_s))
    dev = mask.device
    bi = torch.arange(b, device=dev)[:, None].expand_as(mask)[mask]
    p = pitch[mask]
    v = batch["vel"][mask]
    on = (batch["on_s"][mask] * frames_per_s).long().clamp(0, n_frames - 1)
    off = (batch["off_s"][mask] * frames_per_s).ceil().long().clamp(1, n_frames)
    off = torch.maximum(off, on + 1)
    onsets = torch.zeros(b, N_PITCH, n_frames, device=dev)
    onsets.index_put_((bi, p, on), v, accumulate=True)
    sounding = torch.zeros(b, N_PITCH, n_frames + 1, device=dev)
    sounding.index_put_((bi, p, on), v, accumulate=True)
    sounding.index_put_((bi, p, off), -v, accumulate=True)
    sounding = sounding.cumsum(-1)[..., :n_frames]
    pedal = batch["pedal_frames"][:, :, None, :].expand(b, 2, N_PITCH, n_frames)
    return torch.cat([onsets.clamp(0, 1)[:, None], sounding.clamp(0, 1)[:, None], pedal], 1)


class RollCNN(nn.Module):
    def __init__(self, n_classes: int, length_s: float, frames_per_s: float,
                 channels: list[int], dropout: float) -> None:
        super().__init__()
        self.length_s, self.frames_per_s = length_s, frames_per_s
        layers: list[nn.Module] = []
        c_in = 4
        for i, c in enumerate(channels):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True)]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(2))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c_in, n_classes))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.features(piano_roll(batch, self.length_s, self.frames_per_s)))


class NoteEmbedding(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(len(NOTE_FEATURES), d)
        self.pitch = nn.Embedding(N_PITCH + 1, d, padding_idx=PITCH_PAD)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.proj(batch["x"]) + self.pitch(batch["pitch"])


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


class NoteLSTM(nn.Module):
    def __init__(self, n_classes: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.embed = NoteEmbedding(hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch["mask"]
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(batch), lengths, batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                total_length=mask.shape[1])
        return self.head(masked_mean(h, mask))


class NoteTransformer(nn.Module):
    def __init__(self, n_classes: int, d_model: int, layers: int, heads: int, ff: int,
                 dropout: float, max_notes: int) -> None:
        super().__init__()
        self.embed = NoteEmbedding(d_model)
        self.position = nn.Embedding(max_notes, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch["mask"]
        pos = torch.arange(mask.shape[1], device=mask.device)
        h = self.embed(batch) + self.position(pos)[None]
        h = self.encoder(h, src_key_padding_mask=~mask)
        return self.head(masked_mean(self.norm(h), mask))


def build_model(arch: str, n_classes: int, length_s: float, max_notes: int,
                settings: dict[str, Any]) -> nn.Module:
    if arch == "cnn":
        return RollCNN(n_classes, length_s, settings["frames_per_s"], settings["channels"],
                       settings["dropout"])
    if arch == "lstm":
        return NoteLSTM(n_classes, settings["hidden"], settings["layers"], settings["dropout"])
    if arch == "transformer":
        return NoteTransformer(n_classes, settings["d_model"], settings["layers"],
                               settings["heads"], settings["ff"], settings["dropout"], max_notes)
    raise ValueError(f"Unknown architecture {arch!r}")
