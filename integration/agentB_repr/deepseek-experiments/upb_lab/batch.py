"""Collation of cached rows into exactly the tensors TrainableTTS expects.

One rule, enforced here and checked by ``upb_lab.checks``: a row is either
complete or rejected.  The target audio is never cropped, and every row carries
exactly one positive EOS target (the first invalid frame after its last real
frame).  ``T = max(frames) + 1`` guarantees that slot exists for every row.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Row:
    """One cached training/evaluation row."""

    key: str  # stable id, e.g. "<speaker>/<file>"
    speaker: str
    language: str
    ipa: str
    latents: torch.Tensor  # [T, C] Mimi latents of the complete utterance
    voice: torch.Tensor  # [Tv, C] Mimi latents of the voice prompt
    teacher_ids: list[int]  # pretrained tokenization of ipa
    student_ids: list[int]  # this arm's ids
    prompt_source: str = ""  # provenance of the voice prompt row
    same_speaker: bool = False

    @property
    def frames(self) -> int:
        return int(self.latents.shape[0])


@dataclass
class Collated:
    latents: torch.Tensor  # [B, T, C]
    mask: torch.Tensor  # [B, T] bool, valid frames only
    voice: torch.Tensor  # [B, V, C]
    num_voice: torch.Tensor  # [B]
    teacher_tokens: list[torch.Tensor]
    student_tokens: list[torch.Tensor]
    keys: list[str]
    languages: list[str]

    @property
    def eos_positions(self) -> torch.Tensor:
        """Index of the positive EOS frame per row (first invalid position)."""
        return self.mask.sum(dim=1)


def collate(rows: list[Row], *, device: torch.device | str = "cpu",
            student_ids: list[list[int]] | None = None,
            teacher_ids: list[list[int]] | None = None) -> Collated:
    if not rows:
        raise ValueError("empty batch")
    for row in rows:
        if row.frames < 1:
            raise ValueError(f"{row.key}: empty latents")
        if row.latents.shape[0] != row.frames or row.latents.ndim != 2:
            raise ValueError(f"{row.key}: latents must be [T, C]")
        if len(row.teacher_ids) < 1 or len(row.student_ids) < 1:
            raise ValueError(f"{row.key}: empty token sequence")
    student = student_ids if student_ids is not None else [r.student_ids for r in rows]
    teacher = teacher_ids if teacher_ids is not None else [r.teacher_ids for r in rows]

    batch = len(rows)
    channels = rows[0].latents.shape[-1]
    t_max = max(r.frames for r in rows) + 1  # one guaranteed EOS slot
    v_max = max(int(r.voice.shape[0]) for r in rows)
    latents = torch.zeros(batch, t_max, channels, device=device)
    mask = torch.zeros(batch, t_max, dtype=torch.bool, device=device)
    voice = torch.zeros(batch, v_max, channels, device=device)
    num_voice = torch.zeros(batch, dtype=torch.long, device=device)
    for b, row in enumerate(rows):
        if row.latents.shape[-1] != channels:
            raise ValueError("mixed latent widths in one batch")
        latents[b, : row.frames] = row.latents.to(device)
        mask[b, : row.frames] = True
        num_voice[b] = int(row.voice.shape[0])
        voice[b, : int(row.voice.shape[0])] = row.voice.to(device)
    return Collated(
        latents=latents,
        mask=mask,
        voice=voice,
        num_voice=num_voice,
        teacher_tokens=[torch.tensor(t, dtype=torch.long, device=device) for t in teacher],
        student_tokens=[torch.tensor(t, dtype=torch.long, device=device) for t in student],
        keys=[r.key for r in rows],
        languages=[r.language for r in rows],
    )


def pad_voice(collated: Collated, extra: int) -> Collated:
    """The same batch with ``extra`` repeated voice frames appended.

    Used as the *position* control: the text prefix starts ``extra`` positions
    later while its content is unchanged, so a gap caused only by where the
    text sits is separable from a gap caused by what the text is.
    """
    if extra <= 0:
        return collated
    tail = collated.voice[:, -1:, :].expand(-1, extra, -1)
    return Collated(
        latents=collated.latents,
        mask=collated.mask,
        voice=torch.cat([collated.voice, tail], dim=1),
        num_voice=collated.num_voice + extra,
        teacher_tokens=collated.teacher_tokens,
        student_tokens=collated.student_tokens,
        keys=collated.keys,
        languages=collated.languages,
    )


def restack(collated: Collated, tokens: list[list[int]],
            device: torch.device | str = "cpu") -> Collated:
    """The same audio batch with a different token sequence (rekey controls)."""
    return Collated(
        latents=collated.latents,
        mask=collated.mask,
        voice=collated.voice,
        num_voice=collated.num_voice,
        teacher_tokens=collated.teacher_tokens,
        student_tokens=[torch.tensor(t, dtype=torch.long, device=device) for t in tokens],
        keys=collated.keys,
        languages=collated.languages,
    )
